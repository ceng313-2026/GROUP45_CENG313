import cv2
import io
import numpy as np
import pandas as pd
from PIL import Image
import segmentation_models_pytorch as smp
import os
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import torch.nn as nn
import torch.nn.functional as F
from .data import ForgeryDataset, gt_instances
from .utils import image_score
from scipy.fft import dctn
from scipy.spatial import cKDTree

"""Baseline 0: Trivial Model"""
def predict_all_authentic(df):
    """Her görsele 'authentic' (0) der."""
    return np.zeros(len(df), dtype=int)


"""Baseline 1: SIFT + RANSAC ile klasik copy-move tespiti (eğitim gerektirmez)."""
class SiftCopyMoveDetector:
    """
    Kullanım: det = SiftCopyMoveDetector(); masks = det(row)
    Dönüş: orijinal çözünürlükte (H, W) uint8 maske listesi ([] = authentic).
    """

    def __init__(self, max_side=1024, n_features=3000, ratio=0.6, min_dist=20,
                 min_inliers=10, ransac_thr=3.0, max_instances=3,
                 radius=10, split_regions=False):
        self.max_side = max_side
        self.ratio = ratio                  # Lowe ratio testi eşiği (küçük = daha katı)
        self.min_dist = min_dist            # birbirine bu kadar yakın noktalar eşleşmez (px)
        self.min_inliers = min_inliers      # "sahte" demek için gereken en az tutarlı eşleşme
        self.ransac_thr = ransac_thr
        self.max_instances = max_instances
        self.radius = radius                # maske üretiminde keypoint çevresi (px)
        self.split_regions = split_regions  # True: kaynak ve kopya bölge ayrı instance
        self.sift = cv2.SIFT_create(nfeatures=n_features)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)

    def __call__(self, row):
        img = np.array(Image.open(row.path).convert("RGB"))
        return self.predict(img)

    def predict(self, img_rgb):
        h, w = img_rgb.shape[:2]
        scale = min(1.0, self.max_side / max(h, w))
        small = cv2.resize(img_rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) \
            if scale < 1 else img_rgb
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)

        kps, des = self.sift.detectAndCompute(gray, None)
        if des is None or len(kps) < 2 * self.min_inliers:
            return []

        pts = np.array([k.pt for k in kps], dtype=np.float32)
        pairs = self._match_pairs(pts, des)
        small_masks = self._cluster_masks(pts, pairs, gray.shape)

        return [cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) for m in small_masks]

    def _match_pairs(self, pts, des):
        """Her keypoint için, yeterince uzaktaki en iyi komşuyla ratio testini geçen eşleşmeler."""
        knn = self.matcher.knnMatch(des, des, k=6)
        pairs = []
        for i, ms in enumerate(knn):
            far = [m for m in ms if np.linalg.norm(pts[m.trainIdx] - pts[i]) >= self.min_dist]
            if len(far) >= 2 and far[0].distance < self.ratio * far[1].distance:
                pairs.append((i, far[0].trainIdx))
        return pairs

    def _cluster_masks(self, pts, pairs, shape):
        """RANSAC'i tekrarlayarak her geometrik dönüşüm grubundan bir maske üretir."""
        masks, remaining = [], list(pairs)
        for _ in range(self.max_instances):
            if len(remaining) < self.min_inliers:
                break
            src = pts[[i for i, _ in remaining]]
            dst = pts[[j for _, j in remaining]]
            M, inl = cv2.estimateAffinePartial2D(
                src, dst, method=cv2.RANSAC, ransacReprojThreshold=self.ransac_thr)
            if M is None or inl is None:
                break
            inl = inl.ravel().astype(bool)
            if inl.sum() < self.min_inliers:
                break

            used = [p for p, ok in zip(remaining, inl) if ok]
            idxs = {k for p in used for k in p}
            masks.extend(self._to_masks(pts, idxs, shape))

            # kullanılan eşleşmeleri ve ters yönlerini (j, i) çıkar; aksi halde aynı bölge 2. kez bulunur
            drop = set(used) | {(j, i) for i, j in used}
            remaining = [p for p in remaining if p not in drop]
        return masks

    def _to_masks(self, pts, idxs, shape):
        m = np.zeros(shape, np.uint8)
        for k in idxs:
            cv2.circle(m, (int(pts[k][0]), int(pts[k][1])), self.radius, 1, -1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * self.radius + 1,) * 2)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)
        if not self.split_regions:
            return [m]
        n, lab = cv2.connectedComponents(m)
        return [(lab == c).astype(np.uint8) for c in range(1, n)]

"""Error Level Analysis (ELA) ile copy-move tespiti."""
class ELADetector:
    """
    Görseli belirli bir JPEG kalitesinde yeniden sıkıştırıp farkını alır; kopyala-yapıştır
    yapılan bölgeler farklı bir sıkıştırma geçmişine sahip olduğu için farkta belirgin çıkar.

    Kullanım: det = ELADetector(); masks = det(row)
    Dönüş: orijinal çözünürlükte (H, W) uint8 maske listesi ([] = authentic).
    Arayüz SiftCopyMoveDetector ile aynıdır, evaluate_df ile doğrudan kullanılabilir.
    """

    def __init__(self, quality=90, thr=15, min_area_frac=0.002,
                 max_instances=3, close_radius=5):
        self.quality = quality              # yeniden sıkıştırma kalitesi (düşük = daha güçlü sinyal, daha gürültülü)
        self.thr = thr                      # ELA artığı eşiği (0-255 skala)
        self.min_area_frac = min_area_frac  # bu oranın altındaki bileşenler gürültü sayılır
        self.max_instances = max_instances
        self.close_radius = close_radius    # morfolojik kapama yarıçapı (küçük delikleri doldurur)

    def __call__(self, row):
        img = np.array(Image.open(row.path).convert("RGB"))
        return self.predict(img)

    def predict(self, img_rgb):
        residual = self._ela_residual(img_rgb)
        binary = (residual >= self.thr).astype(np.uint8)

        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * self.close_radius + 1,) * 2)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        n, lab, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        min_area = self.min_area_frac * binary.size
        comps = [(stats[c, cv2.CC_STAT_AREA], lab == c) for c in range(1, n)
                 if stats[c, cv2.CC_STAT_AREA] >= min_area]
        comps.sort(key=lambda t: -t[0])
        return [m.astype(np.uint8) for _, m in comps[:self.max_instances]]

    def _ela_residual(self, img_rgb):
        """Görseli quality'de JPEG olarak belleğe yeniden sıkıştırıp piksel farkının
        kanallar arası maksimumunu (0-255, uint8) döndürür."""
        buf = io.BytesIO()
        Image.fromarray(img_rgb).save(buf, "JPEG", quality=self.quality)
        buf.seek(0)
        recompressed = np.array(Image.open(buf).convert("RGB"))
        diff = np.abs(img_rgb.astype(np.int16) - recompressed.astype(np.int16))
        return diff.max(axis=2).astype(np.uint8)


def tune_ela_params(df, qualities=(70, 80, 90), thresholds=(10, 15, 20, 30), **detector_kwargs):
    """
    df (ör. val_df) üzerinde küçük bir grid search yapar; her (quality, thr) ikilisi için
    ELADetector'ü evaluate_df ile puanlar ve en iyi ikiliyi döndürür.

    Döndürür: (best_quality, best_thr, best_score, results_df)
    results_df, denenen her kombinasyonun skorunu içerir (en iyiden en kötüye sıralı).
    """
    from .utils import evaluate_df

    rows = []
    for q in qualities:
        for t in thresholds:
            det = ELADetector(quality=q, thr=t, **detector_kwargs)
            score = evaluate_df(df, det)
            rows.append({"quality": q, "thr": t, "score": score})

    results = pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)
    best = results.iloc[0]
    return int(best["quality"]), float(best["thr"]), float(best["score"]), results

class DCTCopyMoveDetector:
    """
    DCT tabanlı copy-move forgery detector.

    Kullanım: det = DCTCopyMoveDetector(); masks = det(row)
    Dönüş: Orijinal çözünürlükte uint8 maske listesi ([] = authentic).
    """

    def __init__(self, block_size=16, stride=8, low_freq=5,
                 max_side=512, neighbors=24, min_dist=32,
                 distance_threshold=0.18, displacement_tol=8,
                 min_matches=5, min_area_frac=0.001,
                 max_instances=3, close_size=17):

        self.block_size = block_size
        self.stride = stride
        self.low_freq = low_freq
        self.max_side = max_side
        self.neighbors = neighbors
        self.min_dist = min_dist
        self.distance_threshold = distance_threshold
        self.displacement_tol = displacement_tol
        self.min_matches = min_matches
        self.min_area_frac = min_area_frac
        self.max_instances = max_instances
        self.close_size = close_size

    def __call__(self, row):
        img = np.array(Image.open(row.path).convert("RGB"))
        return self.predict(img)

    def predict(self, img_rgb):
        h, w = img_rgb.shape[:2]

        # Büyük görselleri küçült
        scale = min(1.0, self.max_side / max(h, w))

        if scale < 1.0:
            small = cv2.resize(
                img_rgb,
                (max(1, int(w * scale)), max(1, int(h * scale))),
                interpolation=cv2.INTER_AREA
            )
        else:
            small = img_rgb

        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        sh, sw = gray.shape
        b = self.block_size

        if min(sh, sw) < b:
            return []

        # Örtüşen blokları çıkar
        windows = np.lib.stride_tricks.sliding_window_view(
            gray, (b, b)
        )
        windows = windows[::self.stride, ::self.stride]
        gh, gw = windows.shape[:2]

        patches = np.asarray(
            windows, dtype=np.float32
        ).reshape(-1, b, b)

        # Blokları normalize et
        patches -= patches.mean(axis=(1, 2), keepdims=True)
        patches /= np.maximum(
            patches.std(axis=(1, 2), keepdims=True), 1.0
        )

        # Her bloğa 2D DCT uygula
        coeffs = dctn(
            patches, axes=(-2, -1), norm="ortho"
        )

        # Düşük frekans katsayılarını özellik olarak kullan
        features = coeffs[:, :self.low_freq, :self.low_freq]
        features = features.reshape(len(patches), -1)[:, 1:]

        # Özellik vektörlerini normalize et
        norms = np.linalg.norm(features, axis=1)
        valid = norms > 1e-6

        features = features[valid] / norms[valid, None]

        coords = np.stack(
            np.indices((gh, gw)), axis=-1
        ).reshape(-1, 2)

        coords = coords[valid] * self.stride

        if len(features) < 2:
            return []

        # Benzer blokları KD-tree ile bul
        tree = cKDTree(features)

        k = min(self.neighbors + 1, len(features))
        distances, indices = tree.query(
            features, k=k, workers=-1
        )

        groups = {}

        for i in range(len(features)):
            yi, xi = coords[i]

            for dist, j in zip(
                np.atleast_1d(distances[i]),
                np.atleast_1d(indices[i])
            ):
                j = int(j)

                if j == i or not np.isfinite(dist):
                    continue

                if dist > self.distance_threshold:
                    continue

                yj, xj = coords[j]
                dx = int(xj - xi)
                dy = int(yj - yi)

                # Birbirine yakın blokları ele
                if dx * dx + dy * dy < self.min_dist ** 2:
                    continue

                # Ters eşleşmeleri aynı grupta topla
                if dx < 0 or (dx == 0 and dy < 0):
                    dx, dy = -dx, -dy
                    pair = (j, i)
                else:
                    pair = (i, j)

                key = (
                    int(round(dx / self.displacement_tol)),
                    int(round(dy / self.displacement_tol))
                )

                groups.setdefault(key, set()).add(pair)
                break

        # Eşleşen bloklardan maske üret
        found = []

        for pairs in groups.values():
            if len(pairs) < self.min_matches:
                continue

            mask = np.zeros((sh, sw), dtype=np.uint8)

            for i, j in pairs:
                for idx in (i, j):
                    y, x = coords[idx]

                    cv2.rectangle(
                        mask,
                        (int(x), int(y)),
                        (int(x) + b - 1, int(y) + b - 1),
                        1, -1
                    )

            # Küçük boşlukları doldur
            close_size = max(3, int(self.close_size) | 1)

            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (close_size, close_size)
            )

            mask = cv2.morphologyEx(
                mask, cv2.MORPH_CLOSE, kernel
            )

            if mask.sum() >= self.min_area_frac * sh * sw:
                found.append((int(mask.sum()), mask))

        # En büyük bölgeleri seç
        found.sort(key=lambda item: item[0], reverse=True)

        return [
            cv2.resize(
                mask, (w, h),
                interpolation=cv2.INTER_NEAREST
            )
            for _, mask in found[:self.max_instances]
        ]


def tune_dct_params(df, **detector_kwargs):
    """
    DCT parametrelerini iki aşamada optimize eder.
    İlk aşamada eşikler, ikinci aşamada blok ayarları denenir.
    """

    from itertools import product
    from .utils import evaluate_df

    results = []

    # Aşama 1: Eşikleri optimize et
    for threshold, matches in product(
        (0.08, 0.10, 0.12, 0.14, 0.16),
        (6, 8, 10, 12)
    ):
        params = {
            "distance_threshold": threshold,
            "min_matches": matches,
            "block_size": 16,
            "stride": 8,
            "displacement_tol": 8,
            **detector_kwargs
        }

        score = evaluate_df(df, DCTCopyMoveDetector(**params))
        results.append({**params, "score": score})

    # En iyi iki eşik kombinasyonunu al
    stage1 = pd.DataFrame(results).sort_values(
        "score", ascending=False
    ).head(2)

    # Aşama 2: Blok ayarlarını optimize et
    for _, candidate in stage1.iterrows():
        for block, stride, tolerance in product(
            (8, 16, 24),
            (4, 8, 12),
            (4, 8, 12)
        ):
            params = {
                "distance_threshold": float(
                    candidate["distance_threshold"]
                ),
                "min_matches": int(candidate["min_matches"]),
                "block_size": block,
                "stride": stride,
                "displacement_tol": tolerance,
                **detector_kwargs
            }

            score = evaluate_df(
                df, DCTCopyMoveDetector(**params)
            )
            results.append({**params, "score": score})

    results_df = pd.DataFrame(results).sort_values(
        "score", ascending=False
    ).reset_index(drop=True)

    best = results_df.iloc[0]

    best_params = {
        key: best[key].item()
        for key in (
            "distance_threshold",
            "min_matches",
            "block_size",
            "stride",
            "displacement_tol"
        )
    }

    return best_params, float(best["score"]), results_df


"""Baseline 2: U-net"""
def build_unet(encoder="resnet34", pretrained=True):
    """ImageNet ön-eğitimli encoder'lı U-Net, çıktı: (B, 1, H, W) logit."""
    return smp.Unet(encoder_name=encoder,
                    encoder_weights="imagenet" if pretrained else None,
                    in_channels=3, classes=1)


def _run_epoch(model, loader, loss_fn, device, opt=None, scaler=None):
    train = opt is not None
    model.train(train)
    total, n = 0.0, 0
    for b in tqdm(loader, leave=False):
        x, y = b["image"].to(device), b["mask"].to(device)
        with torch.set_grad_enabled(train):
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                loss = loss_fn(model(x), y)
        if train:
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        total += loss.item() * len(x)
        n += len(x)
    return total / n


"""BCE + Dice kayıp fonksiyonu (az pozitif piksel için)."""
class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight=0.5, eps=1.0):
        super().__init__()
        self.bce_weight = bce_weight
        self.eps = eps

    def forward(self, logits, target):
        logits, target = logits.float(), target.float()
        bce = F.binary_cross_entropy_with_logits(logits, target)
        p = torch.sigmoid(logits)
        inter = (p * target).sum(dim=(1, 2, 3))
        denom = p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
        dice = 1 - (2 * inter + self.eps) / (denom + self.eps)   # boş maskede yanlış pozitifi cezalandırır
        return self.bce_weight * bce + (1 - self.bce_weight) * dice.mean()


def fit(model, train_df, val_df, epochs=10, batch_size=8, lr=3e-4, size=512,
        save_path="/content/checkpoints/unet.pth", num_workers=2):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    tr = DataLoader(ForgeryDataset(train_df, size, augment=True), batch_size=batch_size,
                    shuffle=True, num_workers=num_workers, pin_memory=True)
    va = DataLoader(ForgeryDataset(val_df, size), batch_size=batch_size,
                    shuffle=False, num_workers=num_workers, pin_memory=True)
    loss_fn = BCEDiceLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    best, history = float("inf"), []
    for ep in range(1, epochs + 1):
        tl = _run_epoch(model, tr, loss_fn, device, opt, scaler)
        vl = _run_epoch(model, va, loss_fn, device)
        history.append({"epoch": ep, "train_loss": tl, "val_loss": vl})
        print(f"epoch {ep}/{epochs} | train {tl:.4f} | val {vl:.4f}")
        if vl < best:
            best = vl
            torch.save(model.state_dict(), save_path)
    return history

# U-net post processing
@torch.no_grad()
def predict_probs(model, df, size=512, batch_size=16, num_workers=2):
    """
    df'deki her görsel için (sırayla) olasılık haritası üretir.
    Döndürür: probs (N, size, size) uint8 [0-255], sizes (N, 2) orijinal (h, w).
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    dl = DataLoader(ForgeryDataset(df, size, augment=False), batch_size=batch_size,
                    shuffle=False, num_workers=num_workers)
    probs, sizes = [], []
    for b in tqdm(dl):
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
            logits = model(b["image"].to(device))
        p = torch.sigmoid(logits.float())[:, 0]
        probs.append((p * 255).round().byte().cpu().numpy())
        sizes.append(np.stack([b["h"].numpy(), b["w"].numpy()], axis=1))
    return np.concatenate(probs), np.concatenate(sizes)


def probs_to_instances(prob_u8, h, w, thr=0.5, min_area_frac=0.002,
                       min_score=0.5, max_instances=5):
    """
    Tek bir olasılık haritasından orijinal çözünürlükte (h, w) instance maskeleri listesi üretir.
    Boş liste = 'authentic'.
    """
    p = prob_u8.astype(np.float32) / 255.0
    binary = (p >= thr).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

    min_area = min_area_frac * binary.size
    comps = []
    for c in range(1, n):
        area = stats[c, cv2.CC_STAT_AREA]
        if area < min_area:
            continue
        m = lab == c
        if p[m].mean() < min_score:
            continue
        comps.append((area, m))

    comps.sort(key=lambda t: -t[0])                  # büyükten küçüğe
    return [cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            for _, m in comps[:max_instances]]


def score_probs(df, probs, sizes, idx=None, gt_cache=None, return_per_image=False, **params):
    """
    Olasılık haritalarını verilen ayarlarla instance'lara çevirip oF1 skorunu hesaplar.
    idx: df içindeki konumlar (None = hepsi). gt_cache: {konum: gerçek maskeler} sözlüğü,
    ayar aramasında maskeleri tekrar tekrar diskten okumamak için.
    """
    idx = np.arange(len(df)) if idx is None else np.asarray(idx)
    rows = list(df.itertuples(index=False))
    scores = []
    for i in idx:
        if gt_cache is not None:
            if i not in gt_cache:
                gt_cache[i] = gt_instances(rows[i])
            gt = gt_cache[i]
        else:
            gt = gt_instances(rows[i])
        h, w = sizes[i]
        pred = probs_to_instances(probs[i], int(h), int(w), **params)
        scores.append(image_score(pred, gt))
    mean = float(np.mean(scores))
    return (mean, np.array(scores)) if return_per_image else mean


"""SIFT + U-Net Ensemble"""

def combine_masks(sift_masks, unet_masks, strategy):
    if strategy == "sift_priority":
        return sift_masks if sift_masks else unet_masks

    if strategy == "union":
        if not sift_masks:
            return unet_masks
        if not unet_masks:
            return sift_masks

        mask = np.maximum.reduce(sift_masks + unet_masks)
        return [mask.astype(np.uint8)]

    if strategy == "intersection":
        if not sift_masks or not unet_masks:
            return []

        mask = np.minimum(
            np.maximum.reduce(sift_masks),
            np.maximum.reduce(unet_masks)
        )
        return [mask.astype(np.uint8)] if mask.any() else []

    raise ValueError(f"Unknown strategy: {strategy}")


def evaluate_ensemble(df, model, sift_detector, **unet_params):
    strategies = ["sift_priority", "union", "intersection"]

    scores = {
        name: []
        for name in ["baseline", "sift", "unet"] + strategies
    }

    probs, sizes = predict_probs(model, df)

    for i, row in enumerate(tqdm(
        df.itertuples(index=False), total=len(df)
    )):
        gt = gt_instances(row)

        sift_masks = sift_detector(row)

        h, w = map(int, sizes[i])
        unet_masks = probs_to_instances(
            probs[i], h, w, **unet_params
        )

        scores["baseline"].append(image_score([], gt))
        scores["sift"].append(image_score(sift_masks, gt))
        scores["unet"].append(image_score(unet_masks, gt))

        for strategy in strategies:
            masks = combine_masks(
                sift_masks, unet_masks, strategy
            )
            scores[strategy].append(image_score(masks, gt))

    results = pd.DataFrame([
        {"method": name, "score": np.mean(values)}
        for name, values in scores.items()
    ])

    return results.sort_values(
        "score", ascending=False
    ).reset_index(drop=True)


def predict_ensemble(row, model, sift_detector, **unet_params):
    sift_masks = sift_detector(row)

    # SIFT tahmin ürettiyse doğrudan kullan
    if sift_masks:
        return sift_masks

    # Aksi durumda U-Net tahminini kullan
    sample_df = pd.DataFrame([row._asdict()])

    probs, sizes = predict_probs(model, sample_df)
    h, w = map(int, sizes[0])

    return probs_to_instances(
        probs[0], h, w, **unet_params
    )