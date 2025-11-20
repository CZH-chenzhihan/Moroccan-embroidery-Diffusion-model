"""Efficient Quick Shift color segmentation and area-based region grouping.

The module provides a streamlined QuickShiftSegmenter that uses scikit-image's
optimized ``quickshift`` implementation to avoid the quadratic loops found in
some reference implementations. After color-based segmentation, regions are
bucketed into three area-based groups (small, medium, large) to help drive
downstream processing like stitch-type assignment.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np
from skimage import img_as_float
from skimage.measure import regionprops
from skimage.segmentation import quickshift


SizeMask = Dict[str, np.ndarray]


@dataclass
class RegionSummary:
    """Summary information for a segmented region."""

    label: int
    area: int
    centroid: Tuple[float, float]
    size_bucket: str


class QuickShiftSegmenter:
    """Run Quick Shift segmentation and group regions by area.

    Parameters
    ----------
    ratio:
        Downscaling factor to accelerate Quick Shift (``0 < ratio <= 1``).
    kernel_size:
        Window size for Quick Shift. Larger values merge nearby colors.
    max_dist:
        Maximum distance in color-space / space for merging.
    min_area:
        Minimum region area (in pixels) to keep.
    random_seed:
        Seed forwarded to ``skimage.segmentation.quickshift`` for determinism.
    """

    def __init__(
        self,
        ratio: float = 0.5,
        kernel_size: int = 5,
        max_dist: int = 10,
        min_area: int = 80,
        random_seed: int | None = 0,
    ) -> None:
        self.ratio = ratio
        self.kernel_size = kernel_size
        self.max_dist = max_dist
        self.min_area = min_area
        self.random_seed = random_seed

    def _load_image(self, image_path: str) -> Tuple[np.ndarray, np.ndarray]:
        """Load the image and optionally downscale for faster processing."""

        bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Unable to read image at path: {image_path}")

        if not (0 < self.ratio <= 1):
            raise ValueError("ratio must be in the range (0, 1]")

        if self.ratio == 1:
            resized = bgr
        else:
            h, w = bgr.shape[:2]
            new_size = (int(w * self.ratio), int(h * self.ratio))
            resized = cv2.resize(bgr, new_size, interpolation=cv2.INTER_AREA)

        return bgr, resized

    def _compute_thresholds(self, areas: np.ndarray) -> Tuple[float, float]:
        """Compute two thresholds that split areas into three roughly equal bins."""

        if len(areas) == 0:
            return 0.0, 0.0

        if len(areas) >= 3:
            return tuple(np.quantile(areas, [1 / 3, 2 / 3]))  # type: ignore[return-value]

        # Fallback for few regions: spread thresholds across observed range.
        max_area = float(np.max(areas))
        return max_area / 3.0, 2.0 * max_area / 3.0

    def _bucket_area(self, area: float, small_cutoff: float, medium_cutoff: float) -> str:
        if area <= small_cutoff:
            return "small"
        if area <= medium_cutoff:
            return "medium"
        return "large"

    def segment(self, image_path: str) -> Tuple[np.ndarray, np.ndarray, SizeMask, List[RegionSummary]]:
        """Segment an image and group regions by area.

        Returns
        -------
        original_bgr:
            The original image array.
        labels:
            Integer label map aligned to the original resolution.
        size_masks:
            Dict of binary masks keyed by ``small``, ``medium``, and ``large``.
        region_summaries:
            Per-region metadata including area and area bucket.
        """

        original_bgr, resized_bgr = self._load_image(image_path)
        resized_rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
        resized_float = img_as_float(resized_rgb)

        labels_small = quickshift(
            resized_float,
            ratio=1.0,
            kernel_size=self.kernel_size,
            max_dist=self.max_dist,
            convert2lab=True,
            random_seed=self.random_seed,
        ).astype(np.int32)

        h, w = original_bgr.shape[:2]
        labels = cv2.resize(labels_small, (w, h), interpolation=cv2.INTER_NEAREST).astype(np.int32)

        props = [p for p in regionprops(labels) if p.area >= self.min_area]
        areas = np.array([p.area for p in props])
        small_cutoff, medium_cutoff = self._compute_thresholds(areas)

        size_masks: SizeMask = {
            "small": np.zeros((h, w), dtype=np.uint8),
            "medium": np.zeros((h, w), dtype=np.uint8),
            "large": np.zeros((h, w), dtype=np.uint8),
        }

        summaries: List[RegionSummary] = []
        for prop in props:
            bucket = self._bucket_area(prop.area, small_cutoff, medium_cutoff)
            mask = (labels == prop.label).astype(np.uint8) * 255
            size_masks[bucket] = cv2.bitwise_or(size_masks[bucket], mask)

            summaries.append(
                RegionSummary(
                    label=prop.label,
                    area=int(prop.area),
                    centroid=(float(prop.centroid[0]), float(prop.centroid[1])),
                    size_bucket=bucket,
                )
            )

        return original_bgr, labels, size_masks, summaries


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Quick Shift color segmentation and group regions by area.",
    )
    parser.add_argument("image", help="Path to the image to segment")
    parser.add_argument(
        "--ratio",
        type=float,
        default=0.5,
        help="Downscale ratio for faster processing (0 < ratio <= 1).",
    )
    parser.add_argument("--kernel-size", type=int, default=5, help="Quick Shift kernel size.")
    parser.add_argument("--max-dist", type=int, default=10, help="Quick Shift max_dist parameter.")
    parser.add_argument(
        "--min-area",
        type=int,
        default=80,
        help="Minimum region area (pixels) to keep when grouping.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    segmenter = QuickShiftSegmenter(
        ratio=args.ratio,
        kernel_size=args.kernel_size,
        max_dist=args.max_dist,
        min_area=args.min_area,
    )

    original_bgr, labels, size_masks, summaries = segmenter.segment(args.image)

    print(f"Segmented {len(summaries)} regions >= {segmenter.min_area} px")
    counts = {bucket: int(np.count_nonzero(mask) // 255) for bucket, mask in size_masks.items()}
    print("Pixel counts by bucket:", counts)

    for summary in summaries:
        print(
            f"Label {summary.label:3d} | area={summary.area:6d}px | "
            f"centroid=({summary.centroid[1]:.1f}, {summary.centroid[0]:.1f}) | "
            f"bucket={summary.size_bucket}"
        )

    # Quick visualization: write masks to disk next to the input image.
    base = args.image.rsplit('.', 1)[0]
    for bucket, mask in size_masks.items():
        out_path = f"{base}_mask_{bucket}.png"
        cv2.imwrite(out_path, mask)
        print(f"Saved {bucket} mask to {out_path}")


if __name__ == "__main__":
    main()
