# Content-Aware Image Resizing with Seam Carving

A from-scratch C++ implementation of the **Seam Carving** content-aware image-resizing algorithm. Given an input color image and target dimensions (height and width), the program shrinks the image one pixel at a time by repeatedly removing the least visually prominent connected paths (seams), preserving key foreground subjects better than uniform scaling or naive cropping.

---

## Problem Description

Standard image resizing either scales the entire image uniformly (distorting important objects) or crops the edges (discarding potentially useful content). This project implements **content-aware image resizing** using seam carving to reduce a 3-channel color image from its original dimensions $(H \times W)$ to user-specified target dimensions $(h \times w)$ where $h \le H$ and $w \le W$.

- A **vertical seam** is an 8-connected path of pixels running from the top row to the bottom row, containing exactly one pixel per row.
- A **horizontal seam** is an 8-connected path of pixels running from the left column to the right column, containing exactly one pixel per column.

To keep the core algorithm self-contained, all energy calculation, dynamic programming, backtracking, seam removal, and buffer management are written manually in C++ using **raw dynamically allocated arrays** (no C++ STL containers such as `std::vector`). **OpenCV** is used strictly for image I/O, matrix representation (`cv::Mat`), and matrix transposition (`cv::transpose`).

---

## Program Flow

1. Parse and validate command-line arguments (`<input_image> <target_height> <target_width>`).
2. Load the input image as a 3-channel color matrix using OpenCV and verify that target dimensions are positive and do not exceed the original dimensions.
3. Pre-allocate reusable 2D energy, cumulative-cost, and backtracking arrays sized to `max(H, W) × max(H, W)`, along with a 1D `seam` array of size `max(H, W)`.
4. Remove `W - w` vertical seams by repeating: **compute energy → find minimum-energy seam → remove seam**.
5. If `H - h > 0`, transpose the image, reuse the same vertical seam-removal loop for `H - h` iterations to remove horizontal seams, and transpose the image back.
6. Write the resized image to `output<ext>` in the same directory as the input image (defaulting to `.png` if the input has no extension) and free all allocated buffers.

---

## Approach & Implementation

### 1. Dual-Gradient Energy Calculation (`compute_energy`)

Each interior pixel $(x, y)$ is scored using the **dual-gradient energy function** across all 3 color channels ($C = 3$, central differences):

$$\Delta_x^2 = \sum_{c=0}^{C-1} \bigl(I(x+1, y, c) - I(x-1, y, c)\bigr)^2, \quad \Delta_y^2 = \sum_{c=0}^{C-1} \bigl(I(x, y+1, c) - I(x, y-1, c)\bigr)^2$$

$$E(x, y) = \sqrt{\Delta_x^2 + \Delta_y^2}$$

- OpenCV loads color images in BGR order; because squared differences are summed symmetrically across all three channels, the resulting energy equals the RGB dual-gradient energy.
- Border pixels (`x == 0`, `x == W - 1`, `y == 0`, `y == H - 1`) are assigned a fixed energy of `1000.0f`. Since the maximum interior dual-gradient energy for 8-bit channels is $\sqrt{6 \times 255^2} \approx 624.62$, this discourages seams from cutting prematurely along image edges.

### 2. Seam Identification via Dynamic Programming (`FindSeam`)

Finding the lowest-energy vertical seam is solved bottom-up with dynamic programming using cumulative cost matrix `M` and predecessor-column matrix `B`:

- **Base case:** `M[0][x] = E[0][x]` and `B[0][x] = -1` for all columns `x`.
- **Recurrence (rows `y = 1` to `H - 1`):**
  $$M[y][x] = E[y][x] + \min\bigl(M[y-1][x-1],\, M[y-1][x],\, M[y-1][x+1]\bigr)$$
  Out-of-bounds neighbors use `INF = 1e30f`. The column index of the minimum predecessor is stored in `B[y][x]`, breaking ties deterministically in the order: **straight above**, **top-left**, **top-right**.
- **Backtracking:** Scan the bottom row `M[H - 1][0..W - 1]` for the minimum cumulative energy endpoint and follow `B` upward to populate `seam[y]`.

### 3. Seam Removal (`RemSeam`)

Allocates a `cv::Mat` of dimensions `H × (W - 1)` with the same type, iterates row by row using raw row pointers (`img.ptr<unsigned char>(y)` and `dst.ptr<unsigned char>(y)`), copies all 3 channel bytes for every pixel except column `seam[y]`, and replaces `img` with the reduced matrix.

### 4. Horizontal Seams via Transpose

Rather than duplicating energy, DP, and removal logic for horizontal paths:

- Horizontal seam removal runs inside an `if (removeH > 0)` guard to skip unnecessary transposes when only width changes.
- The image is transposed with `cv::transpose`, passed through the exact same `compute_energy` → `FindSeam` → `RemSeam` pipeline, and transposed back.
- Vertical seams are removed first so that horizontal seam carving operates on the already-narrowed width `w`, lowering total computation when shrinking both dimensions.

### 5. Memory Management & I/O Optimizations

- **No STL containers:** Uses raw heap-allocated 2D arrays (`float **E`, `float **M`, `int **B`) and a 1D array (`int *seam`).
- **Single-allocation buffer reuse:** Computes `maxDim = max(origH, origW)` once, allocates `E`, `M`, `B`, and `seam` a single time, and reuses them across every vertical and horizontal seam iteration instead of reallocating per step.
- **Clean deallocation:** Releases all buffers via `delete[]` on both normal completion and image-write failure paths.
- **In-place progress reporting:** Updates a single terminal line (`\rProgress: <percent>%` with `std::flush`) instead of printing one line per removed seam, handling the `total == 0` no-op case safely.

---

## Complexity Analysis

Let $H, W$ be the original height and width, $h, w$ be the target height and width, $\Delta W = W - w$, $\Delta H = H - h$, and $M = \max(H, W)$.

- **Time per seam (on an $r \times c$ image):** $O(r \cdot c)$ for energy calculation, DP seam identification, and seam removal.
- **Total time:** $O\bigl(\Delta W \cdot H \cdot \frac{W + w}{2} + \Delta H \cdot w \cdot \frac{H + h}{2}\bigr)$, bounded by $O\bigl((\Delta W + \Delta H) \cdot H \cdot W\bigr)$.
- **Auxiliary space:** $O(M^2)$ for the reusable `E`, `M`, and `B` matrices (plus $O(M)$ for `seam`), along with $O(H \cdot W)$ for the image buffer during seam removal and transposition.

---

## Prerequisites

- A C++ compiler with C++17 support (required for `<filesystem>`)
- OpenCV 4 C++ development libraries and `pkg-config`

See the [OpenCV Linux installation guide](https://docs.opencv.org/4.x/d7/d9f/tutorial_linux_install.html) if OpenCV is not yet installed.

---

## Compilation

```bash
g++ -std=c++17 2025201084_A1_Q1.cpp -o seam_carving $(pkg-config --cflags --libs opencv4)
```

---

## Usage

```bash
./seam_carving <input_image> <target_height> <target_width>
```

**Arguments:**
- `<input_image>`: Path to the input 3-channel color image.
- `<target_height>`: Desired output height in pixels (`1 <= target_height <= original_height`).
- `<target_width>`: Desired output width in pixels (`1 <= target_width <= original_width`).

**Example:**
```bash
./seam_carving input_image.png 400 600
```

**Output:**
- Prints the original dimensions, number of vertical and horizontal seams to remove, live progress percentage, final resized dimensions, and output file path.
- Saves the resized image as `output<ext>` in the same directory as `<input_image>` (using `.png` if `<input_image>` has no extension).

---

## Limitations

- Supports image **shrinking only** (`target_height <= original_height` and `target_width <= original_width`); seam insertion/enlargement is not implemented.
- Expects a 3-channel color image (`cv::IMREAD_COLOR`).
- Recomputes the full dual-gradient energy matrix after each seam removal for simplicity and exactness (incremental updates near the removed seam would be faster on very large images).
- Always writes to `output<ext>` in the input image's directory.

---

## References

- [Wikipedia — Seam Carving](https://en.wikipedia.org/wiki/Seam_carving)
- [Princeton COS 226 — Seam Carving Specification](https://www.cs.princeton.edu/courses/archive/fall17/cos226/assignments/seam/index.html)
- [OpenCV Documentation — Linux Installation](https://docs.opencv.org/4.x/d7/d9f/tutorial_linux_install.html)
