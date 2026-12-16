import cv2
import numpy as np

OUTPUT_STRIDE = 16


def select_keypoints(points: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Select one [id, score, x, y] prediction per joint for the main person."""
    h, w = mask.shape
    x, y = points[:, 2:].T
    points = points[(x >= 0) & (x < w) & (y >= 0) & (y < h)]
    if not len(points):
        return points

    # Bridge small gaps in the silhouette, then allow joints just outside its edge.
    kernel = np.ones((OUTPUT_STRIDE + 1, OUTPUT_STRIDE + 1), np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(mask, kernel))
    if count > 1:
        largest = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
        subject = cv2.dilate((labels == largest).astype(np.uint8), kernel)
        x, y = points[:, 2:].astype(int).T
        points = points[subject[y, x] != 0]

    # Nearby grid cells vote for the same joint. Keep the strongest prediction
    # in the neighborhood with the most support, independent of grid order.
    _, scores, x, y = points.T
    points = points[np.lexsort((y, x, -scores))]
    selected = []
    for joint in np.unique(points[:, 0]):
        candidates = points[points[:, 0] == joint]
        xy = candidates[:, 2:]
        neighbors = np.linalg.norm(xy[:, None] - xy, axis=2) <= OUTPUT_STRIDE
        support = neighbors @ candidates[:, 1]
        cluster = candidates[neighbors[support.argmax()]]
        selected.append(cluster[0])
    return np.asarray(selected, dtype=points.dtype).reshape(-1, 4)
