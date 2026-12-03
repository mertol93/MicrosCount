# MicrosCount

**Open-source microscopy image analysis with a point-and-click interface.** No programming needed.

MicrosCount has two modules:

| Module | Analysis | What it measures | Typical images |
|---|---|---|---|
| **Bio & Cells** | Nuclear translocation | Nuclear/cytoplasmic (N/C) intensity ratio of a protein (e.g. NF-κB p65/RelA) for every cell and every field, summarised over conditions and repetitions, with fold changes, responders and comparisons | Fluorescence or confocal: a nuclear stain (DAPI, Hoechst) + a target channel |
| **Materials & Mechanics** | SEM porosity | Porosity, pore sizes, pore-size distribution and pore density of every image, summarised over samples and repetitions, with changes against a reference sample and comparisons | Scanning electron micrographs of membranes, rocks, foams… |

It reads **TIFF, PNG and JPEG** (8/16-bit, greyscale, single-colour and merged RGB exports, multi-channel TIFF) and installs on **Windows, macOS and Linux**.

> ### 📄 Please cite
> If you use MicrosCount in published work, please cite:
>
> Acarer-Arat, S., Pir, İ., Tüfekci, M., Güneş-Durak, S., Akman, A., & Tüfekci, N. (2024). Heavy Metal Rejection Performance and Mechanical Performance of Cellulose-Nanofibril-Reinforced Cellulose Acetate Membranes. *ACS Omega*, 9(41), 42159–42171. https://doi.org/10.1021/acsomega.4c03038
>
> GitHub's **"Cite this repository"** button (right-hand panel) gives this reference in APA and BibTeX. Every results folder also contains a `CITATION.txt`, which additionally lists the method papers for the analysis you used (see [Method references](#method-references)).

![Bio & Cells: nuclear translocation, per-cell preview](docs/images/translocation_preview.png)

---

## Download and install

Download the installer for your system from the **[Releases page](https://github.com/mertol93/microscount/releases/latest)**:

| System | File | How to install |
|---|---|---|
| Windows 10/11 (64-bit) | `MicrosCount-<version>-Windows-x64-Setup.exe` | Double-click and follow the wizard. No administrator rights needed. If SmartScreen says *"Windows protected your PC"*, click **More info → Run anyway** (the installer is not code-signed). |
| macOS, Apple silicon (M1–M4) | `MicrosCount-<version>-macOS-arm64.dmg` | Open the DMG and drag **MicrosCount** to **Applications**. On first launch, right-click the app and choose **Open**. If macOS still refuses, go to **System Settings → Privacy & Security** and click **Open Anyway**. The app is not notarised by Apple. |
| macOS, Intel | `MicrosCount-<version>-macOS-x86_64.dmg` | As above. |
| Ubuntu / Debian | `microscount_<version>_amd64.deb` | `sudo apt install ./microscount_<version>_amd64.deb`, then start *MicrosCount* from the applications menu. |
| Any Linux | `MicrosCount-<version>-x86_64.AppImage` | `chmod +x MicrosCount-*.AppImage` and double-click it. |
| Any Linux | `MicrosCount-<version>-Linux-x86_64.tar.gz` | Extract, then run `./install.sh` to add a menu entry (or run `./MicrosCount` directly). |

The Linux builds need glibc 2.35 or newer (Ubuntu 22.04, Debian 12, Fedora 36 or later).

Python users can instead run `pip install git+https://github.com/mertol93/microscount` and then `microscount`.

---

## Bio & Cells: nuclear translocation

### Quick start

1. **Add images.** Use *Add files…* or *Add folder…*, paste a path into the box below them, or drag files or folders onto the table. A folder brings every image in it and in all its subfolders, at any depth. MicrosCount pairs each nuclear-stain image with its target image:
   - blue single-colour exports are the nuclear stain, green or red ones the target;
   - files are paired by name (`img_ch00`/`img_ch01`, `C1-x`/`C2-x`, `…DAPI`/`…AF488`); if names don't match, by image content (the same nuclei appear in both channels);
   - multi-channel TIFFs and merged RGB images are used as they are;
   - in a Leica LAS X export, a third channel with no signal (e.g. an unused `_ch02`) and the `MetaData` folder are skipped.

   Right-click a row to swap or change a pairing.
2. **Check the conditions and repetitions.** They are read from the names (see [Conditions and repetitions](#conditions-and-repetitions)) and can be edited in the table or with *Set condition…* / *Set repetition…*.
3. **Choose the method.** The paper method (Noursadeghi et al. 2008) is always computed. *Also measure every cell* (on by default) adds the per-cell lab protocol.
4. **Check the settings.** The defaults are the lab protocol: nuclei filtered at size 0–Infinity px² and circularity 0.20–1.00, rolling-ball background subtraction with a 50 px radius, the cytoplasm from the nucleus (boundary 1, nuclear stain) to the cell outline (boundary 2, target channel), cells on the image edge excluded, Background_Mean from the cell-free area. *Cytoplasm* can be set to a perinuclear ring instead. *Pixel size → From scale bar…* reads a burned-in scale bar.
5. **Describe the experiment** (optional). Choose the **control condition**, add **comparisons** (e.g. drug vs vehicle at each time point), set the order of the conditions and, if needed, a different reference for a condition's fold change. Without comparisons, every condition is compared with the control.
6. **Preview** a field. Measured nuclei (boundary 1) are outlined in cyan, cells (boundary 2) in magenta with their cytoplasm shaded magenta, the cell-free area used for Background_Mean is tinted yellow, and cells that are not measured are outlined in red. Hover over a cell to see its values.
7. **Analyse all fields.** Results open in the *Results* tab and are saved to a new folder next to your images.

Repetitions analysed at different times can be put together afterwards with **Combine saved results…**: choose the folder that holds their result folders. A result folder of one repetition becomes one repetition, named after the folder; conditions of one repetition analysed separately are joined by their repetition labels.

### Conditions and repetitions

- **Automatic (default).** If the file names in a folder name several conditions, as in a microscope export (`Experiment_vehicle-1_ch00.tif`, `Experiment_stimulus 30 min-2_ch00.tif` …), the condition is the file name without the shared experiment name before the first `_` and without the trailing field number, and **each folder is one repetition**. Otherwise **each folder is a condition** and its parent folder the repetition, unless the folders are named like repetitions (`rep1`, `batch 2`, `day-3`, `R4` or a date): then the folder above them is the condition (`vehicle/rep1` → condition `vehicle`, repetition `1`).
- **File names** or **Folder names** force one of the two.
- A field number is a number at the end of the name after `-`, `_` or `#`, in brackets, or after *field*/*pos*; a number after a plain space (`dose 10`) stays part of the condition.
- Spellings that differ only in case, spaces or separators (`stimulus 30 min`, `Stimulus-30min`) are treated as one condition, so repetitions line up; signs count (`drug +` and `drug -` are two conditions).
- Repetition labels are shortened to what tells the folders apart (`…EXPERIMENT-3`, `…EXPERIMENT-4` → `3`, `4`); folders with the same name (`day1/SEM`, `day2/SEM`) are told apart by the folders above them.
- A repetition folder that holds only one condition is read the way the other folders are (`Experiment_vehicle-1` → `vehicle`).
- Repetitions of one experiment hold mostly the same conditions. Folders that share fewer than half of their conditions are separate experiments (unless they are named like repetitions), so a tree of several studies can be added at once: a condition name found in more than one study takes its study's folder name (`Study A/control`, `Study B/control`).

### How an experiment is summarised

| Level | Value |
|---|---|
| **Cell** | N/C = Nuc_corr ÷ Cyto_corr (per-cell protocol) |
| **Field** | median N/C of its measured cells (per cell), or the paper-method N/C |
| **Condition, in each repetition** | mean ± SD of its field values; fold change = value ÷ value of its reference condition (the control unless set) in the same repetition; responders = share of cells above the 95th percentile of the control's cells in the same repetition (adjustable) |
| **Condition, across repetitions** | mean ± SD of the repetition values |
| **Comparison** | in each repetition: difference and Welch's t-test on the field values; across repetitions: the difference in each repetition, whether its direction agrees, and a paired t-test on the repetition values when there are at least three repetitions; the ratio B/A as a geometric mean with its 95% confidence interval and a paired t-test on the logarithms |
| **Fold-change ratio** | for two conditions that each have their own reference (drug + stimulus against drug, vehicle + stimulus against vehicle): fold change of one ÷ fold change of the other, per repetition and across repetitions with its 95% confidence interval and a paired t-test on the log fold changes. It answers whether the drug changes the response; 1 = no change |
| **Sensitivity** | every comparison again with the other measures of N/C the run holds (raw intensities or after the rolling ball, the second cytoplasm) and for cells of matched size, so that a result that depends on how N/C is measured is noted |

Fields from one dish are technical replicates, so the within-repetition test is exploratory; the repetitions are the independent replicates, and with three of them the confidence intervals are the more useful measure of what the data allow. Paper-method means leave out fields whose automatic threshold failed (nuclear mask over 60% or under 0.2% of the field, or target mask over 97% or under 0.5%); this can be switched off.

### What you get

| File | Contents |
|---|---|
| `results.xlsx` | *Read me* (what every number means), *Summary*, *Comparisons*, *Sensitivity*, *Conditions*, *Shape*, *Fields*, *Cells*, *Settings* and *How to cite* in one workbook |
| `summary.csv` | One row per condition: its value in each repetition, mean ± SD across repetitions, fold change, responders |
| `comparisons.csv` | Each comparison in each repetition and across repetitions |
| `sensitivity.csv` | Each comparison with every measure of N/C and for cells of matched size, and whether they agree |
| `shape.csv` | Cell shape per repetition and condition (median cell and nucleus area, neighbours, solidity), against the condition's reference |
| `per_condition.csv` | One row per repetition and condition: field values (mean ± SD), pooled cell statistics, fold change, responders, paper-method ratio |
| `per_field.csv` | One row per field: per-cell summary, paper-method ratio and its threshold check, background, warnings |
| `per_cell.csv` | One row per nucleus: position, area, perimeter, circularity, solidity, cell area, neighbours, Nuc_Mean, Cyto_Mean, Background_Mean, Nuc_corr, Cyto_corr, N/C, C/N, the N/C of the same cell measured in the other ways, and why it was not measured if it wasn't |
| `histograms.csv` | The paper method's normalised nuclear and cytoplasmic histograms |
| `summary.png`, `cells.png`, `histograms.png` | Field values per condition in each repetition and across repetitions; a SuperPlot of the cells (coloured by repetition, with each repetition's value); paper histograms |
| `overlays/*.png` | What was measured in every field |
| `settings.yaml` | Every setting, the experiment design and the input files. Reopen it with *File → Open settings / previous analysis* or `microscount run settings.yaml` to repeat the run. |
| `CITATION.txt` | How to cite |

![Bio & Cells: results of an experiment with two repetitions](docs/images/translocation_results.png)

### Checks

Every field is checked as it is measured, and warnings appear in the preview, the log and the *Fields* sheet: a failed automatic threshold (and the fallback used for the nuclei), nuclei much smaller than in the rest of the run, a condition whose cells are more than 20% larger or smaller than its reference's (cell size by itself changes N/C), a comparison whose direction depends on how N/C is measured, specks smaller than a tenth of a nucleus that pass the size filter, saturated pixels, DAPI and target channels out of register, almost no cell-free area or a Background_Mean above half the cytoplasmic level, JPEG input, and fields where no cell passed the filters.

## Materials & Mechanics: SEM porosity

### Quick start

1. **Add SEM images.** Use *Add files…* or *Add folder…*, paste a path into the box below them, or drag files or folders onto the table. A folder brings every image in it and in all its subfolders, at any depth. Pores should be the darkest regions; tick *Pores are bright* otherwise.
2. **Check the samples and repetitions.** They are read from the names (see [Samples and repetitions](#samples-and-repetitions)) and can be edited in the table or with *Set sample…* / *Set repetition…*.
3. **Check the pixel size of every image.** FEI / Thermo Fisher and Zeiss SEM TIFFs record it, as do calibrated TIFFs (ImageJ, OME); the table shows where each value comes from. For other images, set a *Default pixel size* (the MATLAB script's *Resolution*), type it into the table, or measure the scale bar with *From scale bar…*. A bare TIFF resolution tag, which many programs write, counts only when there is no default, and print resolutions (72–2400 dpi) are ignored. Without a pixel size, sizes are given in pixels.
4. **Data bar.** The information bar at the bottom of an SEM image is left out automatically: its height is read from the file (FEI / Thermo Fisher) or found in the image, as a block of graphics (also when it is blurred, as in a figure or a screenshot) or as white text written over the bottom of the micrograph (Philips / FEI XL30). *From scale bar…* measures the scale bar in either kind, also one split by its label (|– 5 µm –|). Choose *None* or a number of rows to override this.
5. **Describe the experiment** (optional). Choose the **reference sample** (e.g. the unmodified membrane), add **comparisons**, set the order of the samples and, if needed, a different reference for a sample's changes. Without comparisons, every sample is compared with the reference.
6. **Preview** an image. Pores are shaded red with yellow outlines and the left-out data bar is tinted blue; the original, the MATLAB-style depth map, the binary segmentation and the pore segmentation are one click away. The preview lists the porosity, pore count, pore diameters, threshold, pixel size and data bar, and any warnings.
7. **Analyse all images.** Results open in the *Results* tab and are saved to a new folder next to your images.

Repetitions analysed at different times can be put together afterwards with **Combine saved results…**: choose the folder that holds their result folders. A result folder of one repetition becomes one repetition, named after the folder; samples of one repetition analysed separately are joined by their repetition labels.

![Materials & Mechanics: SEM porosity preview](docs/images/porosity_preview.png)

### Samples and repetitions

- **Automatic (default).** If the file names in a folder name several samples (`Membrane_neat_01.tif`, `Membrane_filled_01.tif` …), the sample is the file name without the parts all names share and without the trailing image number, and **each folder is one repetition** (an independently made membrane or batch). Otherwise **each folder is a sample** and its parent folder the repetition, unless the folders are named like repetitions (`rep1`, `batch 2`, `day-3`, `R4` or a date): then the folder above them is the sample (`CA/batch-1` → sample `CA`, repetition `1`). A sample name found in several places for one repetition takes as much of its path as tells them apart (`PES/neat/batch-1`, `PSf/neat/batch-1` → `PES/neat`, `PSf/neat`). Folders that share fewer than half of their samples are separate studies rather than repetitions, and a sample name found in two studies takes the study's folder name (`Study A/neat`, `Study B/neat`).
- **File names** or **Folder names** force one of the two. The naming rules are those of Bio & Cells (see [Conditions and repetitions](#conditions-and-repetitions)).

### How an experiment is summarised

| Level | Value |
|---|---|
| **Image** | porosity; pore count; mean, median, d10, d90, area-weighted mean and largest equivalent pore diameter; pore density; mean circularity |
| **Sample, in each repetition** | mean ± SD of its images; change = 100 × (value ÷ value of its reference sample − 1) in the same repetition |
| **Sample, across repetitions** | mean ± SD of the repetition values (with one repetition: of the images) |
| **Comparison** | in each repetition: difference and Welch's t-test on the image values; across repetitions: the change in each repetition, whether its direction agrees, and a paired t-test on the repetition values when there are at least three repetitions |
| **Pore-size distribution** | the share of pores and of pore area in each diameter bin, pooled over the images of a sample in each repetition and in all repetitions |

Images of one membrane are technical replicates, so the within-repetition test is exploratory; the repetitions are the independent replicates. Changes in porosity are relative (10% → 12% is +20%); the difference in percentage points is in the *Comparisons* sheet.

### What you get

| File | Contents |
|---|---|
| `results.xlsx` | *Read me* (what every number means), *Summary*, *Comparisons*, *Samples*, *Images*, *Pores*, *Distribution*, *Settings* and *How to cite* in one workbook |
| `summary.csv` | One row per sample: mean ± SD of every measure and its change against the reference |
| `comparisons.csv` | Each comparison of each measure, in each repetition and across repetitions |
| `per_sample.csv` | One row per repetition and sample, with the pores of its images pooled |
| `per_image.csv` | One row per image: every measure, the pixel size and where it came from, the data bar, the thresholds, the SEM settings recorded in the file and any warnings |
| `per_pore.csv` | One row per pore: position, area, equivalent diameter, perimeter, circularity, and whether it is cut by the image edge |
| `pore_size_distribution.csv` | Pores per diameter bin (number, %, cumulative %) and area % for each sample, per repetition and pooled |
| `summary.png`, `distribution.png` | Porosity and mean pore diameter per sample (images coloured by repetition, with mean ± SD); pore-size distributions and their cumulative curves |
| `images/*.png` | For every micrograph: the overlay, the MATLAB script's binary segmentation, depth map and pore-space segmentation, and its pore-size distribution |
| `settings.yaml` | Every setting, the experiment design and the input files. Reopen it with *File → Open settings / previous analysis* or `microscount run settings.yaml` to repeat the run. |
| `CITATION.txt` | How to cite |

![Materials & Mechanics: results of two samples in two repetitions](docs/images/porosity_results.png)

### Checks

Every image is checked as it is measured, and warnings appear in the preview, the log and the *Images* sheet: a porosity above 60% or below 0.5% (are the pores the darkest class, and is the number of thresholds right?), fewer than 20 pores, more than a quarter of the pores cut by the image edge, one pore covering more than a tenth of the image, saturated pixels (charging), low contrast and JPEG input. The summary notes images without a pixel size and samples whose images were taken at different pixel sizes.

Two checks show how far a result can be trusted:
- **Uneven brightness.** The image is analysed again with its large-scale brightness evened out (ImageJ's rolling ball, radius 15% of the image). When the pores found then overlap less than 40% (Jaccard index) with the pores found before, the pores follow charging, shading or an unstable threshold rather than the surface, and the image is flagged. On 31 micrographs from published membrane figures it flagged 20: every one with visible shading or charging, and others whose threshold was unstable.
- **Number of thresholds.** The porosity with N = 2 to 6 is listed for every image (preview and *Images* sheet), because the darkest of N + 1 classes shrinks as N grows: choose N for the kind of image, and check it against tracing (below).

### Check against your own tracing

The surest test of the settings is a few images whose pores an expert has traced. Save each mask next to its image with `_pores` added to the name (`membrane_01.tif` → `membrane_01_pores.png`, same size): white = pore, black = solid, mid-grey = not traced. In Fiji: outline the pores (*Wand* or *Freehand* tool, Shift to add), *Edit ▸ Selection ▸ Create Mask*, and save the mask as PNG. Then

```bash
microscount materials check path/to/traced --n-thresholds 4 --out scores.csv
```

analyses every image that has a mask with the given settings (or `--config settings.yaml`) and reports the porosity found and traced, the overlap of the pore pixels, the share of traced pores found, the share of found pores that are traced pores, the ratio of mean pore diameters, and how many pieces a pore is split into. In the window, *Check against traced pores…* does the same with the settings shown and saves the scores next to the images. Masks are never analysed as images.

---

## Methods

### Nuclear translocation: paper method

This re-implements Noursadeghi et al. (2008), *J. Immunol. Methods* 329:194–200, as published with ImageJ 1.39:

1. a 3 × 3 median filter on both channels (ImageJ *Median…*, radius 1);
2. ImageJ 1.39's automatic IsoData threshold (*Image ▸ Adjust ▸ Threshold ▸ Auto*, with its modal-bin clipping) of each filtered channel, keeping pixels at or above the level;
3. nuclear ROI = the nuclear-stain mask; cytoplasmic ROI = target mask minus nuclear mask;
4. N/C = mean *unfiltered* target intensity in the nuclear ROI ÷ that in the cytoplasmic ROI over the whole field; zero-valued pixels are not counted, as in the paper's ImageJ histograms.

The paper's cytoplasmic ROI is thresholded on the channel being measured, and nothing is subtracted as background, so the ratio is pulled towards 1 when translocation is strong. The per-cell protocol avoids this.

### Nuclear translocation: per-cell lab protocol

The laboratory's ImageJ protocol, automated for every cell:

- **Boundary 1, nuclei:** the nuclear stain is smoothed (Gaussian, σ = 2 px), thresholded with the same automatic threshold, and holes are filled. Objects with more than 1.2 × the area of a typical nucleus are split along the valleys of their distance map (watershed). Particles are 8-connected and filtered as by *Analyze Particles*: size 0–Infinity px², circularity 4π·area/perimeter² between 0.20 and 1.00 with ImageJ's traced perimeter, and nuclei touching the image edge or a burned-in annotation are excluded.
- **When the nuclear threshold fails:** on a dim, hazy stain with bright debris, ImageJ 1.39's automatic threshold, computed on an 8-bit histogram, can settle in the background peak. A threshold has failed when it lies less than 2.5 noise SDs above the background of the smoothed stain, or puts less than 0.2% or more than half of the field in the nuclei. The nuclei are then found with IsoData (Ridler–Calvard, scikit-image's implementation) on the stain smoothed twice as much (σ = 4 px), if that passes the same check. Boundary 1 changes N/C, so once a field of a run needs this (and holds cells, not just debris), every field is measured with it, except where IsoData fails; the *Read me* says so, and the *Fields* sheet gives each field's method (`segmentation_method`). The fallback can be turned off in the advanced settings (`nuclear_threshold_fallback: none`, `--nuclear-fallback none`).
- **Target:** *Process ▸ Subtract Background*, rolling ball radius 50 px, ImageJ's algorithm reproduced exactly. From here on only the target is measured; the nuclear stain only places boundary 1.
- **Boundary 2, cells:** the background-subtracted target is smoothed (Gaussian, σ = 2 px) and counts as cell where it is more than 3 noise SDs above the cell-free background; holes smaller than a tenth of a nucleus are filled and thin spurs removed. That contour lies outside the edge of a bright cell by the blur of the optics and of the smoothing, so near it the outline is moved in to the half maximum of the edge (half way between the background and the cell just inside); dim edges barely move. Every nucleus then grows into the cell area around it, brighter and nearer pixels first (a compact watershed seeded with the nuclei, like CellProfiler's secondary objects), so neighbouring cells meet along the dimmest line between them, or half way where the target shows none. Particles smaller than a tenth of a typical nucleus (debris) get no cell. The outline can instead follow an ImageJ threshold method or a manual value, exactly as that threshold draws it.
- **Regions:** the nucleus, inside boundary 1; the cytoplasm, from boundary 1 to boundary 2 (the cell minus every nucleus in it); and the cell-free area of the field. The cytoplasm can instead be a ring 0.3 × the nucleus diameter wide around the nucleus, as in high-content screening (pixels closer to a neighbouring nucleus go to that nucleus, and only pixels on a cell count), or all cell pixels within reach of the nucleus (territory).
- **Values:** Nuc_Mean, Cyto_Mean and Background_Mean of the background-subtracted target; Nuc_corr = Nuc_Mean − Background_Mean, Cyto_corr = Cyto_Mean − Background_Mean, N/C = Nuc_corr ÷ Cyto_corr and C/N = Cyto_corr ÷ Nuc_corr. The *Cells* sheet also gives each cell's area and cytoplasm pixels.
- **The same cells, measured in other ways:** the rolling ball also removes part of a broad, flat cytoplasm, and how much depends on the cell's shape. So every cell is measured on the raw target as well, with the background of the cell-free area of the raw image (`nc_raw`); with *Measure intensities on: raw target* the raw values become the main measure and the rolling ball only finds the cells (`measure_on: raw`, `--measure-on raw`; then `nc_rolling_ball` is the other one). A second cytoplasm is measured with the same nuclei and background: the ring in a whole-cell run, the whole cell otherwise (`nc_ring` or `nc_cell`; `second_cytoplasm`). A gap of 1–2 px between the nucleus and its cytoplasm (`ring_gap_px`, `--ring-gap`) keeps blur from the nucleus out of the cytoplasm at low magnification; it is 0 by default, as in the protocol. The main measure decides which cells count.
- **Cell shape:** each cell's nuclear solidity and neighbours (other nuclei within 2.5 nucleus diameters) are recorded with its areas. The *Shape* sheet compares each condition's median cell and nucleus area with its reference, and the *Sensitivity* sheet repeats every comparison for cells of matched size: within up to five classes of cell area (quantiles of both conditions' cells, at least 10 cells of each per class), averaged over the classes.
- A cell is not measured, with the reason recorded, if its nucleus fails the size or circularity filter, if its nucleus or its outline touches the image edge or an excluded region, if it has fewer than 15 cytoplasm pixels, or if Cyto_corr ≤ 0. Optional: exclude saturated cells, clumps or irregular shapes.

The whole-cell N/C is higher than the ring's: the thin edges of a cell are dimmer than the cytoplasm around the nucleus (the cell is thinner there, not poorer in the protein), and the whole cell includes them. How much depends on where boundary 2 lies, so compare conditions analysed with the same cell outline settings, and check the outlines in the preview. For the same reason a treatment that changes cell shape (spreading, rounding) changes the whole-cell N/C without moving the protein; at low numerical aperture the optical section is thicker than the cell, so intensities follow cell thickness as well. When the *Shape* sheet shows such a change, check the *Sensitivity* sheet: a result that holds with the ring and for cells of matched size does not come from cell shape.

Every filter, the rolling-ball radius, the cytoplasm region, the cell outline threshold and the background can be changed in the settings.

### SEM porosity

This is a Python port of `SEM_Porosity.m` by Arash Rabbani (BSD-3-Clause), the script used for the membrane SEM analysis in Acarer-Arat et al. (2024). Each MATLAB step keeps its MATLAB semantics:

1. `rgb2gray`;
2. `multithresh(I, N)`, including MATLAB's `fminsearch` search for N ≥ 3 (an *exhaustive* global search is available as an option);
3. pores are the darkest class;
4. `bwmorph(…,'majority')`;
5. a city-block distance map, `medfilt2`, and an 8-connected watershed from its regional minima to separate touching pores (Meyer's flooding in MATLAB's pixel order, so the watershed lines fall where MATLAB puts them);
6. `bwareaopen(…, 9)`;
7. equivalent pore radius = pixel size × √(area/π);
8. porosity = pore fraction before the watershed split.

Around this core, for images straight from the microscope:
- the pixel size of every image: from the SEM metadata or the TIFF calibration, typed, or a default;
- the SEM data bar, left out of every calculation;
- per pore: equivalent diameter, perimeter and circularity (ImageJ's traced perimeter); per image: diameter statistics, pore density and the checks above.

Options, all off by default so that results match the MATLAB script:
- a fixed pore threshold instead of `multithresh`;
- counting more than one dark class as pore;
- leaving edge-cut pores out of the size statistics;
- bright pores.

### Input handling

- **TIFF:** 8/16/32-bit, multi-page, multi-channel (ImageJ, OME), RGB and palette. Pixel size is read from FEI / Thermo Fisher or Zeiss SEM metadata, OME or ImageJ metadata, or the resolution tags. Z/T stacks are max-projected.
- **PNG / JPEG:**
  - greyscale, RGB, palette (decoded through the palette) and 16-bit PNG, including 16-bit RGB;
  - single-colour exports (e.g. a blue DAPI snapshot) are recognised and the populated channel is used;
  - burned-in annotations such as scale bars, text, labels and measurements are detected from colour and excluded from every calculation, however much of the image's bright end they make up; black-and-white measurement labels drawn into a micrograph are not recognised, so save images without them (or draw them in colour).
- **Use raw exports for quantification.** Microscope "snapshots" are display-scaled 8-bit images and JPEG is lossy, so prefer raw TIFF (or 16-bit) exports.

---

## Validation

| Check | Result |
|---|---|
| ImageJ 1.39 automatic thresholds (*Auto* and *Convert to Mask*) vs ImageJ 1.39u built from source, 80 histograms | **identical** |
| Paper method vs ImageJ 1.39u on a synthetic field and on a 2048 × 2048 confocal field | identical thresholds, ROI areas, means and ratio |
| ImageJ 1.54 *Default* threshold vs ImageJ 1.54 on 2,000 random histograms | **2,000/2,000 identical** |
| Paper method with the current *Default* threshold vs ImageJ 1.54 on two 2048 × 2048 confocal fields | pixel-identical ROIs; identical means and ratios |
| Rolling ball (*Subtract Background*) vs ImageJ 1.54, radius 30, 40 and 50 px, on two confocal fields | **pixel-identical** |
| *Analyze Particles* area, perimeter and circularity vs ImageJ 1.54 (655 and 782 particles) | **identical** |
| SEM porosity vs the original MATLAB outputs (Rabbani's sample images, *Resolution* 0.459 µm) | binary segmentation and pore segmentation after the watershed split **pixel-identical**; porosity (0.09945, 0.19567), pore count (330, 453) and mean pore radius identical |
| SEM watershed vs Meyer's flooding written out pixel by pixel, on 120 random images | identical |
| SEM data bars and scale bars on 37 micrographs from published membrane figures (resized and JPEG-compressed; graphic bars and bars written over the image) | bars found in 36 of 37; scale bars measured in 32, each within 1 px of the length read by eye, none wrong |
| SEM porosity on synthetic membrane surfaces with known pores (`validation/sem_benchmark.py`, 6 images per case), default N = 4 | flat dark pores: porosity 3.2% found for 5.1% true, overlap 0.63, diameters 0.77 × true; pores with a dark core in grey walls (as in secondary-electron images): 1.3% for 5.1%, overlap 0.25, diameters 0.52 × true |
| The same with N = 2 | flat pores: 5.1% for 5.1%, overlap 0.99; pores with grey walls: 3.6% for 5.1%, overlap 0.71; uneven brightness 0.68, charging patches 0.42. On textured real surfaces N = 2 can take much of the surface as pore, so N is a choice to check against traced images |
| Per-cell protocol on synthetic cells with a known N/C of 0.6, 1.0 and 2.5 | whole-cell cytoplasm: median 0.64, 1.02 and 2.42; perinuclear ring: 0.63, 0.99 and 2.26; the paper method gives 0.71, 1.03 and 2.18 (pulled towards 1) |
| Failed nuclear threshold: dim, hazy nuclear stain with bright debris, synthetic fields with a known N/C of 2.0 (2 fields) | ImageJ 1.39 *Auto* lies 0.3–0.4 noise SD above the background: median N/C 1.17 and 27.8. With the IsoData fallback: 1.99 and 1.99, 67 of 81 cells each; fields where *Auto* works are unchanged |
| Cell outlines (boundary 2) against the true cells, synthetic fields with a known N/C of 2.5 (5 fields each) | separate cells: overlap (Jaccard) median 0.99 over 281 cells, N/C 2.43; touching cells: overlap median 0.91 over 439 cells, N/C 2.54 |

The ImageJ comparisons can be re-run with the Java programs in [`validation/`](validation). The unit tests (`pytest`) check stored ImageJ and MATLAB reference values, and `microscount selftest` runs a quick check of the main steps on any computer.

## Command line

The installers include `microscount-cli`, and a pip install provides `microscount`:

```bash
# Bio & Cells: nuclear translocation (paper method + per-cell lab protocol)
microscount bio translocation path/to/images --out results
microscount bio translocation rep1/ rep2/ rep3/ --control "vehicle" \
    --compare "vehicle" "drug" --compare "stimulus" "drug + stimulus" --out results
microscount bio translocation path/to/images --method paper          # Noursadeghi et al. 2008 only
microscount bio translocation path/to/images --size 50-inf --circularity 0.2-1 --rolling-ball 30
microscount bio translocation path/to/images --cytoplasm ring          # perinuclear ring instead of the whole cell
microscount bio translocation path/to/images --cell-threshold 12       # cell outlines at a grey value (or otsu, li …)
microscount bio translocation path/to/images --nuclear-fallback none   # keep the nuclear threshold where it fails
microscount bio translocation path/to/images --measure-on raw --ring-gap 2   # raw intensities; 2 px gap at the nucleus
microscount bio combine results_rep1/ results_rep2/ --control "vehicle"   # repetitions analysed separately
microscount run results/settings.yaml                                 # repeat a saved analysis (or a combine.yaml)

# Materials & Mechanics: SEM porosity
microscount materials porosity path/to/sem --reference "neat" --out results   # pixel sizes from the SEM files
microscount materials porosity batch1/ batch2/ batch3/ --pixel-size 0.459 --reference "neat" \
    --compare "neat" "filled" --out results
microscount materials porosity path/to/sem --pixel-size 0.459 --n-thresholds 4 --data-bar 60
microscount materials combine results_batch1/ results_batch2/ --reference "neat"
microscount materials check path/to/traced --n-thresholds 2 --out scores.csv   # settings vs hand-traced pores

microscount modules      # list the modules and analyses
microscount selftest
```

A folder given on the command line is searched with all its subfolders, at any depth; `--no-subfolders` limits it to the folder itself.

Bio & Cells options: `--conditions-from auto|name|folder`, `--repetition`, `--control`, `--compare A B` (repeatable), `--reference CONDITION REFERENCE` (repeatable), `--order`, `--responder-percentile`, `--keep-failed-paper-fields`, `--no-subfolders`.

SEM porosity options: `--pixel-size` (for images that record none), `--ignore-file-pixel-size`, `--data-bar auto|none|ROWS`, `--n-thresholds`, `--threshold GREY`, `--edge-pores-out`, `--bright-pores`, `--samples-from auto|name|folder`, `--sample`, `--repetition`, `--reference`, `--compare A B` and `--relative-to SAMPLE REFERENCE` (repeatable), `--order`, `--no-subfolders`.

`microscount translocation` and `microscount porosity` remain as shortcuts.

## Building from source

```bash
git clone https://github.com/mertol93/microscount && cd microscount
pip install -e .[dev]
pytest
microscount            # opens the GUI
```

Installers are built with PyInstaller by [`.github/workflows/build.yml`](.github/workflows/build.yml) on GitHub's Windows, macOS and Linux runners. Each frozen app runs its self-test and a headless GUI start before it is packaged. To build locally, run `packaging/build_windows.ps1`, `packaging/build_macos.sh` or `packaging/build_linux.sh`.

The code is organised by module: `microscount/bio` (nuclear translocation, file pairing, experiment summaries), `microscount/materials` (SEM porosity, sample summaries), `microscount/core` (image reading, thresholds, the ImageJ routines, naming rules, experiment statistics, figures and tables), `microscount/gui` and `microscount/cli.py`. New analyses are registered in `microscount/modules.py`.

**Releasing:** bump `__version__` in `src/microscount/_version.py` (and `version` in `CITATION.cff`), then push to `main`. CI tests the code, builds all installers and publishes release `v<version>` with the installers attached.

## Method references

Please also cite the method papers for the analysis you used. These references are in `CITATION.txt` in every results folder.

- **Nuclear translocation (paper method):** Noursadeghi, M., Tsang, J., Haustein, T., Miller, R. F., Chain, B. M., & Katz, D. R. (2008). Quantitative imaging assay for NF-κB nuclear translocation in primary human macrophages. *Journal of Immunological Methods*, 329(1–2), 194–200. https://doi.org/10.1016/j.jim.2007.10.015
- **ImageJ routines (per-cell protocol):**
  - Schneider, C. A., Rasband, W. S., & Eliceiri, K. W. (2012). NIH Image to ImageJ: 25 years of image analysis. *Nature Methods*, 9(7), 671–675. https://doi.org/10.1038/nmeth.2089
  - Sternberg, S. R. (1983). Biomedical image processing. *Computer*, 16(1), 22–34. https://doi.org/10.1109/MC.1983.1654163
- **SuperPlots (the cells chart):** Lord, S. J., Velle, K. B., Mullins, R. D., & Fritz-Laylin, L. K. (2020). SuperPlots: Communicating reproducibility and variability in cell biology. *Journal of Cell Biology*, 219(6), e202001064. https://doi.org/10.1083/jcb.202001064
- **SEM porosity (original MATLAB code):**
  - Rabbani, A., & Salehi, S. (2017). Dynamic modeling of the formation damage and mud cake deposition using filtration theories coupled with SEM image processing. *Journal of Natural Gas Science and Engineering*, 42, 157–168. https://doi.org/10.1016/j.jngse.2017.02.047
  - Ezeakacha, C. P., Rabbani, A., Salehi, S., & Ghalambor, A. (2018). Integrated image processing and computational techniques to characterize formation damage. *SPE International Conference and Exhibition on Formation Damage Control*.

## Licence

MicrosCount is free software under the **GNU General Public License v3.0 or later** (see [`LICENSE`](LICENSE)). It comes with no warranty.

It bundles third-party components under their own licences, including Qt for Python (LGPL-3.0) and A. Rabbani's SEM_Porosity (BSD-3-Clause); see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

Bug reports and suggestions are welcome on the [issue tracker](https://github.com/mertol93/microscount/issues).
