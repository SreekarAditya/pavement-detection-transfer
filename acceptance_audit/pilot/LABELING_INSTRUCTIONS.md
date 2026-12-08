# Labeling instructions: crack audit of a transferred detector (Ecuador network)

Read once before the trial. The same rules apply to both auditors. Do not discuss individual images with the other auditor until the audit is complete: the 50 shared images measure how far two people agree when they work independently.

## What to label

Draw a box around every **crack** in the road surface. Cracks are the three crack classes of the RDD2022 dataset (Arya et al., 2024, Table 1, from the RDD2018 definitions), labeled here as one class:

- **Longitudinal crack** (D00): a linear crack running along the direction of travel, typically in the wheel path.
- **Transverse crack** (D10): a linear crack running across the road.
- **Alligator crack** (D20): a connected network of cracks over part of the pavement or the whole width.

Do **not** label: **block cracking** (cracks forming a pattern of roughly rectangular blocks; the Ecuador dataset labels it as its own class, and the registered class mapping leaves it out of the crack classes), potholes (they are another class), patches, construction joints and their cracks (RDD2018 kept these as separate classes that RDD2022 does not use), road markings, shadows, stains, curbs, or anything off the road surface.

## How to draw the boxes

The rules below are practical choices, the same for both auditors. RDD2022 states only that each damage instance is enclosed by a bounding box.

1. **One box per crack.** A crack that continues without a visible break gets one box, even if it is long. A crack with a clear gap in it gets one box per piece.
2. **Alligator cracking:** one box around the whole connected cracked area, not one box per cell of the network.
3. **Tight boxes:** the box edges touch the outermost visible part of the crack.
4. **When in doubt whether something is a crack, decide in about two seconds and move on.** If you would not report it as road damage in a field survey, do not box it.
5. **No cracks in the image:** press **Save and next** with no boxes. An empty image is a valid answer.
6. Distant cracks near the horizon count if you can see them as cracks at the image's normal size. Do not zoom outside the tool.

## Using the tool

- Drag to draw a box. **Z** (or Backspace) removes the last box. **Enter** saves and opens the next image.
- **P** pauses the timer (use it for any break). The timer measures labeling time, which the paper reports.
- You never see the detector's boxes or the dataset's labels. The tool tells you only whether to continue.
- After each batch (65 images in the audit order) the tool runs the test. If one auditor finishes the batch first, the page says to wait; press **Refresh** when the other auditor is done.
- A batch that has been tested cannot be changed. Before pressing Enter, check the image once.

Reference: Arya, D., Maeda, H., Ghosh, S. K., Toshniwal, D., & Sekimoto, Y. (2024). RDD2022: A multi-national image dataset for automatic road damage detection. *Geoscience Data Journal*, 11(4). doi:10.1002/gdj3.260 (check the author list against the PDF before citing).
