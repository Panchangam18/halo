"""Score vector paths against image evidence. Masks gate locations but never generate edges."""

try:
    import cv2
except ImportError:
    cv2 = None  # Held-out targets are precomputed.
import numpy as np
from geometry import count_self_crossings, retrace_fraction


def direction(x, y):
    norm = np.maximum(1e-7, np.hypot(x, y))
    return np.column_stack((x / norm, y / norm))


def hits(source, tangent, query, query_tangent):
    # Only the nearest point earns credit. Crossing an edge at 90 degrees earns none.
    field = np.zeros((256, 256), np.uint8)
    x, y = np.rint(source).astype(int).clip(0, 255).T
    field[y, x] = 1
    dist, labels = cv2.distanceTransformWithLabels(1 - field, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    lookup = np.zeros((int(labels.max()) + 1, 2), np.float32)
    lookup[labels[y, x]] = tangent
    u, v = np.rint(query).astype(int).clip(0, 255).T
    d = dist[v, u]
    dot = np.abs((lookup[labels[v, u]] * query_tangent).sum(1)).clip(0, 1)
    return (0.65 * np.exp(-0.5 * (d / 4) ** 2) + 0.35 * np.exp(-0.5 * (d / 10) ** 2)) * dot**2


def exact_hits(source, tangent, query, query_tangent):
    # Keyless eval uses exact point distances on any machine, independent of OpenCV.
    credit = []
    for start in range(0, len(query), 128):
        q = query[start : start + 128]
        d2 = (source[None, :, 0] - q[:, None, 0]) ** 2 + (source[None, :, 1] - q[:, None, 1]) ** 2
        nearest = d2.argmin(1)
        d2 = d2[np.arange(len(q)), nearest]
        dot = (tangent[nearest] * query_tangent[start : start + 128]).sum(1).clip(-1, 1)
        credit.append((0.65 * np.exp(-d2 / 32) + 0.35 * np.exp(-d2 / 200)) * dot**2)
    return np.concatenate(credit)


def harmonic(a, b):
    return 2 * a * b / max(1e-9, a + b)


class Target:
    @classmethod
    def from_archive(cls, archive):
        obj = cls.__new__(cls)
        with np.load(archive, allow_pickle=False) as data:
            for name in ("points", "tangent", "inner", "weight", "protected"):
                setattr(obj, name, data[name])
        obj.lookup = exact_hits
        return obj

    def __init__(self, photo, mask):
        self.lookup = hits
        self.gray = cv2.cvtColor(
            cv2.resize(np.asarray(photo), (256, 256), interpolation=cv2.INTER_AREA),
            cv2.COLOR_RGB2GRAY,
        )
        fg = (cv2.resize(mask, (256, 256), interpolation=cv2.INTER_NEAREST) > 127).astype("uint8")
        components, labels, stats, _ = cv2.connectedComponentsWithStats(fg)
        if components < 2:
            raise ValueError("Empty mask")
        self.fg = fg = (labels == 1 + np.argmax(stats[1:, 4])).astype("uint8")
        inside = cv2.distanceTransform(fg, cv2.DIST_L2, 5)
        outside = cv2.distanceTransform(1 - fg, cv2.DIST_L2, 5)
        allowed = outside <= 4
        allowed[:4] = allowed[-4:] = False
        allowed[:, :4] = allowed[:, -4:] = False
        smooth = cv2.GaussianBlur(self.gray, (0, 0), 1.35)
        gx, gy = [cv2.Sobel(smooth, cv2.CV_32F, *diff) for diff in [(1, 0), (0, 1)]]
        mag = np.hypot(gx, gy)
        hi = max(18, np.percentile(mag[allowed], 84))
        edges = cv2.Canny(smooth, 0.45 * hi, hi, L2gradient=True)
        broad = cv2.Canny(
            cv2.GaussianBlur(self.gray, (0, 0), 3),
            0.23 * hi,
            0.52 * hi,
            L2gradient=True,
        )
        persistent = cv2.dilate(broad, np.ones((7, 7), np.uint8)) > 0
        _, labels, stats, _ = cv2.connectedComponentsWithStats(((edges > 0) & allowed).astype("uint8"))
        length = stats[labels, 4]
        use = (labels > 0) & (length >= 9)
        if use.sum() < 32:
            raise ValueError("Too little photographic evidence")
        y, x = np.nonzero(use)
        self.points = np.column_stack((x, y))
        self.tangent = direction(-gy[use], gx[use])
        self.inner = inside[use] > 10
        density = cv2.boxFilter(use.astype("float32"), -1, (23, 23), normalize=False)
        # Prefer isolated, high-contrast contours that survive blurring.
        weight = (0.25 + 0.75 * persistent) * np.minimum(1.0, mag / (hi * 1.6)) * np.minimum(1.0, length / 38)
        weight /= np.maximum(1, density / 27) ** 0.8
        self.weight = weight[use]

        # A pale surface can contain an important contour. Exempt a band around visual evidence.
        dist = cv2.distanceTransform((~use).astype("uint8"), cv2.DIST_L2, 5)
        light = np.clip((smooth.astype(np.float32) - 155) / 80, 0, 1)
        flat = np.exp(-((mag / 55) ** 2))
        self.protected = light**2 * flat * np.clip((dist - 3) / 7, 0, 1)

    def negative_space(self, line):
        # Approximately one sample per pixel. Count visits, including retraces, rather than unique pixels.
        x, y = np.rint(line).astype(int).clip(0, 255).T
        visits = np.zeros((256, 256), np.float32)
        np.add.at(visits, (y, x), 1.0)
        sums = np.pad(visits, ((9, 8), (9, 8))).cumsum(0).cumsum(1)
        nearby = sums[y + 17, x + 17] - sums[y, x + 17] - sums[y + 17, x] + sums[y, x]
        # A single diagonal traverses at most 25 pixels of a 17x17 window.
        crowd = np.clip((nearby - 26) / 38, 0, 1)
        mass = float(np.sum(self.protected[y, x] * (1 + crowd)))
        # Forgive a short connector. The absolute term stops dilution with more ink elsewhere.
        excess = max(0, mass - 12)
        return mass, float(np.exp(-1.6 * excess / len(line) - excess / 1050))

    def score(self, path512):
        xy = np.asarray(path512, float) / 2
        if len(xy) < 2 or not np.isfinite(xy).all():
            return {"score": 0.0}
        cum = np.r_[0, np.linalg.norm(np.diff(xy, axis=0), axis=1).cumsum()]
        length = float(cum[-1])
        if length < 1 or length > 8000:
            return {"score": 0.0}
        s = np.linspace(0, length, int(np.ceil(length)) + 1)
        line = np.column_stack([np.interp(s, cum, k) for k in xy.T])
        tangent = direction(*np.gradient(line, axis=0).T)
        precision = self.lookup(self.points, self.tangent, line, tangent)
        precision[((line < 0) | (line > 256)).any(1)] = 0
        p = float(precision.mean())
        credit = self.lookup(line, tangent, self.points, self.tangent)

        def avg(m):
            return float(np.average(credit[m], weights=self.weight[m]))

        overall = avg(slice(None))
        inner = avg(self.inner) if self.inner.sum() >= 32 else overall
        outer = avg(~self.inner) if (~self.inner).sum() >= 32 else overall
        recall = 0.5 * overall + 0.5 * harmonic(inner, outer)
        retrace = retrace_fraction(line)
        crossings = count_self_crossings(line)
        keep = np.exp(-2.5 * max(0, retrace - 0.055) - 0.025 * max(0, crossings - 10) - max(0, length - 2200) / 1050)
        protected_ink, clean = self.negative_space(line)
        return {
            "score": float(harmonic(p, recall) * keep * clean),
            "light_ink": protected_ink,
            "clean": clean,
            "precision": p,
            "recall": recall,
            "inner": inner,
            "outer": outer,
            "retraced": retrace,
            "crossings": crossings,
            "length": length,
            "keep": float(keep),
        }
