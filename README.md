# AutoPanoStitch: An automatic panorama stitching MATLAB package

[![View Automatic panoramic image stitcher (AutoPanoStitch) on File Exchange](https://www.mathworks.com/matlabcentral/images/matlab-file-exchange.svg)](https://www.mathworks.com/matlabcentral/fileexchange/105850-automatic-panoramic-image-stitcher-autopanostitch) [![Open in MATLAB Online](https://www.mathworks.com/images/responsive/global/open-in-matlab-online.svg)](https://matlab.mathworks.com/open/github/v1?repo=preethamam/AutomaticPanoramicImageStitching-AutoPanoStitch-MATLAB)

AutoPanoStitch is an automatic panorama stitching package which is native to MATLAB that detects and matches local features (SIFT, vl_SIFT, HARRIS, FAST, SURF, BRISK, ORB and KAZE), estimates transformations via RANSAC/MLESAC, and refines camera parameters with bundle adjustment. It supports planar, cylindrical, spherical, equirectangular (360x180), stereographic, Mercator, fisheye, Vedutismo (Panini), orthographic and little planet projections, can identify multiple panoramas in a set, and uses gain compensation and multiband blending for seamless composites. The pipeline is parallel-ready and highly configurable to balance speed and accuracy, with a simple entry script (main.m) and sample datasets to help you get started quickly. AutoPanoStitch mainly follows the routine described in the paper [Automatic Panoramic Image Stitching using Invariant Features](https://link.springer.com/article/10.1007/s11263-006-0002-3) by Brown and Lowe, which is also used by [AutoStitch](https://matthewalunbrown.com/autostitch/autostitch.htm) and many other commercial image stitching software. AutoPanoStitch routines are written from scratch except keypoints extractors. Although native to the MATLAB, most of the routines are optimized to speedup gains.

# Stitched images 1:

| Type           | Images                              |
| -------------- | ----------------------------------- |
| Stitched image | ![pano_full](assets/church_01.jpeg) |
| Crop box       | ![pano_bbox](assets/church_02.jpeg) |
| Cropped image  | ![pano_crop](assets/church_03.jpeg) |

# Stitched images 2:

| Type           | Images                                    |
| -------------- | ----------------------------------------- |
| Stitched image | ![result_26](assets/grand_canyon_01.jpeg) |
| Cropped image  | ![cropped](assets/grand_canyon_02.jpeg)   |

# Comparison with other stitching programs

The same image sets stitched with AutoPanoStitch, [AutoStitch](https://matthewalunbrown.com/autostitch/autostitch.htm), the [OpenCV Stitcher](https://docs.opencv.org/4.x/d2/d8d/classcv_1_1Stitcher.html) and [OpenPano](https://github.com/ppwwyyxx/OpenPano). These are selected examples, not a benchmark: the first three sets work in every program, and the others show where the results differ. The images are reduced in size but not cropped or retouched. Click one to enlarge it.

<table>
  <tr>
    <th width="25%">AutoPanoStitch</th>
    <th width="25%">AutoStitch</th>
    <th width="25%">OpenCV Stitcher</th>
    <th width="25%">OpenPano</th>
  </tr>
  <tr>
    <td colspan="4"><b>Grand Canyon</b>, 35 images. All four programs stitch the set.</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/comparison/grand_canyon_autopanostitch.jpeg"><img src="assets/comparison/grand_canyon_autopanostitch.jpeg" width="200" alt="Grand Canyon, AutoPanoStitch"></a></td>
    <td align="center"><a href="assets/comparison/grand_canyon_autostitch.jpeg"><img src="assets/comparison/grand_canyon_autostitch.jpeg" width="200" alt="Grand Canyon, AutoStitch"></a></td>
    <td align="center"><a href="assets/comparison/grand_canyon_opencv.jpeg"><img src="assets/comparison/grand_canyon_opencv.jpeg" width="200" alt="Grand Canyon, OpenCV Stitcher"></a></td>
    <td align="center"><a href="assets/comparison/grand_canyon_openpano.jpeg"><img src="assets/comparison/grand_canyon_openpano.jpeg" width="200" alt="Grand Canyon, OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>Rainier</b>, 12 images. All four programs stitch the set.</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/comparison/rainier_autopanostitch.jpeg"><img src="assets/comparison/rainier_autopanostitch.jpeg" width="200" alt="Rainier, AutoPanoStitch"></a></td>
    <td align="center"><a href="assets/comparison/rainier_autostitch.jpeg"><img src="assets/comparison/rainier_autostitch.jpeg" width="200" alt="Rainier, AutoStitch"></a></td>
    <td align="center"><a href="assets/comparison/rainier_opencv.jpeg"><img src="assets/comparison/rainier_opencv.jpeg" width="200" alt="Rainier, OpenCV Stitcher"></a></td>
    <td align="center"><a href="assets/comparison/rainier_openpano.jpeg"><img src="assets/comparison/rainier_openpano.jpeg" width="200" alt="Rainier, OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>Castle building</b>, 5 images. All four programs stitch the set. The OpenCV Stitcher leaves a darker patch in the sky.</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/comparison/castle_building_autopanostitch.jpeg"><img src="assets/comparison/castle_building_autopanostitch.jpeg" width="200" alt="Castle building, AutoPanoStitch"></a></td>
    <td align="center"><a href="assets/comparison/castle_building_autostitch.jpeg"><img src="assets/comparison/castle_building_autostitch.jpeg" width="200" alt="Castle building, AutoStitch"></a></td>
    <td align="center"><a href="assets/comparison/castle_building_opencv.jpeg"><img src="assets/comparison/castle_building_opencv.jpeg" width="200" alt="Castle building, OpenCV Stitcher"></a></td>
    <td align="center"><a href="assets/comparison/castle_building_openpano.jpeg"><img src="assets/comparison/castle_building_openpano.jpeg" width="200" alt="Castle building, OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>Half Dome</b>, 14 images. OpenCV Stitcher: Half Dome appears twice, and the right side is misplaced.</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/comparison/half_dome_autopanostitch.jpeg"><img src="assets/comparison/half_dome_autopanostitch.jpeg" width="200" alt="Half Dome, AutoPanoStitch"></a></td>
    <td align="center"><a href="assets/comparison/half_dome_autostitch.jpeg"><img src="assets/comparison/half_dome_autostitch.jpeg" width="200" alt="Half Dome, AutoStitch"></a></td>
    <td align="center"><a href="assets/comparison/half_dome_opencv.jpeg"><img src="assets/comparison/half_dome_opencv.jpeg" width="200" alt="Half Dome, OpenCV Stitcher"></a></td>
    <td align="center"><a href="assets/comparison/half_dome_openpano.jpeg"><img src="assets/comparison/half_dome_openpano.jpeg" width="200" alt="Half Dome, OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>Yosemite</b>, 4 images. OpenCV Stitcher: the right side is incomplete, with a visible seam.</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/comparison/yosemite_autopanostitch.jpeg"><img src="assets/comparison/yosemite_autopanostitch.jpeg" width="200" alt="Yosemite, AutoPanoStitch"></a></td>
    <td align="center"><a href="assets/comparison/yosemite_autostitch.jpeg"><img src="assets/comparison/yosemite_autostitch.jpeg" width="200" alt="Yosemite, AutoStitch"></a></td>
    <td align="center"><a href="assets/comparison/yosemite_opencv.jpeg"><img src="assets/comparison/yosemite_opencv.jpeg" width="200" alt="Yosemite, OpenCV Stitcher"></a></td>
    <td align="center"><a href="assets/comparison/yosemite_openpano.jpeg"><img src="assets/comparison/yosemite_openpano.jpeg" width="200" alt="Yosemite, OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>Newspaper (flat scan)</b>, 4 images. OpenCV Stitcher: parts are repeated and the right side is missing. OpenPano: the page is curved and the text is doubled.</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/comparison/newspaper_autopanostitch.jpeg"><img src="assets/comparison/newspaper_autopanostitch.jpeg" width="200" alt="Newspaper (flat scan), AutoPanoStitch"></a></td>
    <td align="center"><a href="assets/comparison/newspaper_autostitch.jpeg"><img src="assets/comparison/newspaper_autostitch.jpeg" width="200" alt="Newspaper (flat scan), AutoStitch"></a></td>
    <td align="center"><a href="assets/comparison/newspaper_opencv.jpeg"><img src="assets/comparison/newspaper_opencv.jpeg" width="155" alt="Newspaper (flat scan), OpenCV Stitcher"></a></td>
    <td align="center"><a href="assets/comparison/newspaper_openpano.jpeg"><img src="assets/comparison/newspaper_openpano.jpeg" width="200" alt="Newspaper (flat scan), OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>Timestep 1 (parallax)</b>, 6 images. AutoStitch and OpenPano: objects are blurred or appear several times.</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/comparison/timestep_1_autopanostitch.jpeg"><img src="assets/comparison/timestep_1_autopanostitch.jpeg" width="200" alt="Timestep 1 (parallax), AutoPanoStitch"></a></td>
    <td align="center"><a href="assets/comparison/timestep_1_autostitch.jpeg"><img src="assets/comparison/timestep_1_autostitch.jpeg" width="200" alt="Timestep 1 (parallax), AutoStitch"></a></td>
    <td align="center"><a href="assets/comparison/timestep_1_opencv.jpeg"><img src="assets/comparison/timestep_1_opencv.jpeg" width="200" alt="Timestep 1 (parallax), OpenCV Stitcher"></a></td>
    <td align="center"><a href="assets/comparison/timestep_1_openpano.jpeg"><img src="assets/comparison/timestep_1_openpano.jpeg" width="200" alt="Timestep 1 (parallax), OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>Stanford 1</b>, 3 images. AutoStitch: the panorama is tilted. OpenPano: the panorama is badly distorted.</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/comparison/stanford_1_autopanostitch.jpeg"><img src="assets/comparison/stanford_1_autopanostitch.jpeg" width="200" alt="Stanford 1, AutoPanoStitch"></a></td>
    <td align="center"><a href="assets/comparison/stanford_1_autostitch.jpeg"><img src="assets/comparison/stanford_1_autostitch.jpeg" width="200" alt="Stanford 1, AutoStitch"></a></td>
    <td align="center"><a href="assets/comparison/stanford_1_opencv.jpeg"><img src="assets/comparison/stanford_1_opencv.jpeg" width="200" alt="Stanford 1, OpenCV Stitcher"></a></td>
    <td align="center"><a href="assets/comparison/stanford_1_openpano.jpeg"><img src="assets/comparison/stanford_1_openpano.jpeg" width="200" alt="Stanford 1, OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>NSH (360°)</b>, 36 images. AutoStitch: some images are misaligned and blurred.</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/comparison/nsh_autopanostitch.jpeg"><img src="assets/comparison/nsh_autopanostitch.jpeg" width="200" alt="NSH (360°), AutoPanoStitch"></a></td>
    <td align="center"><a href="assets/comparison/nsh_autostitch.jpeg"><img src="assets/comparison/nsh_autostitch.jpeg" width="200" alt="NSH (360°), AutoStitch"></a></td>
    <td align="center"><a href="assets/comparison/nsh_opencv.jpeg"><img src="assets/comparison/nsh_opencv.jpeg" width="200" alt="NSH (360°), OpenCV Stitcher"></a></td>
    <td align="center"><a href="assets/comparison/nsh_openpano.jpeg"><img src="assets/comparison/nsh_openpano.jpeg" width="200" alt="NSH (360°), OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>University of Washington (360°)</b>, 18 images. AutoStitch and OpenPano: the panorama is badly distorted. OpenCV Stitcher: visible brightness bands.</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/comparison/uwashington_autopanostitch.jpeg"><img src="assets/comparison/uwashington_autopanostitch.jpeg" width="200" alt="University of Washington (360°), AutoPanoStitch"></a></td>
    <td align="center"><a href="assets/comparison/uwashington_autostitch.jpeg"><img src="assets/comparison/uwashington_autostitch.jpeg" width="200" alt="University of Washington (360°), AutoStitch"></a></td>
    <td align="center"><a href="assets/comparison/uwashington_opencv.jpeg"><img src="assets/comparison/uwashington_opencv.jpeg" width="200" alt="University of Washington (360°), OpenCV Stitcher"></a></td>
    <td align="center"><a href="assets/comparison/uwashington_openpano.jpeg"><img src="assets/comparison/uwashington_openpano.jpeg" width="44" alt="University of Washington (360°), OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>CMU2 (360°)</b>, 13 images. AutoStitch: the result is almost entirely white. OpenCV Stitcher: the panorama is broken into tilted parts. OpenPano: no result.</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/comparison/cmu2_autopanostitch.jpeg"><img src="assets/comparison/cmu2_autopanostitch.jpeg" width="200" alt="CMU2 (360°), AutoPanoStitch"></a></td>
    <td align="center"><a href="assets/comparison/cmu2_autostitch.jpeg"><img src="assets/comparison/cmu2_autostitch.jpeg" width="200" alt="CMU2 (360°), AutoStitch"></a></td>
    <td align="center"><a href="assets/comparison/cmu2_opencv.jpeg"><img src="assets/comparison/cmu2_opencv.jpeg" width="200" alt="CMU2 (360°), OpenCV Stitcher"></a></td>
    <td align="center">No result</td>
  </tr>
  <tr>
    <td colspan="4"><b>CMU0 (360°)</b>, 38 images. AutoStitch: the result is almost entirely white. OpenPano: the images are badly distorted and mixed together.</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/comparison/cmu0_autopanostitch.jpeg"><img src="assets/comparison/cmu0_autopanostitch.jpeg" width="200" alt="CMU0 (360°), AutoPanoStitch"></a></td>
    <td align="center"><a href="assets/comparison/cmu0_autostitch.jpeg"><img src="assets/comparison/cmu0_autostitch.jpeg" width="200" alt="CMU0 (360°), AutoStitch"></a></td>
    <td align="center"><a href="assets/comparison/cmu0_opencv.jpeg"><img src="assets/comparison/cmu0_opencv.jpeg" width="200" alt="CMU0 (360°), OpenCV Stitcher"></a></td>
    <td align="center"><a href="assets/comparison/cmu0_openpano.jpeg"><img src="assets/comparison/cmu0_openpano.jpeg" width="200" alt="CMU0 (360°), OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>Tall buildings</b>, 5 images. AutoStitch: the panorama lies on its side. OpenPano: the panorama is badly distorted.</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/comparison/tall_buildings_autopanostitch.jpeg"><img src="assets/comparison/tall_buildings_autopanostitch.jpeg" width="190" alt="Tall buildings, AutoPanoStitch"></a></td>
    <td align="center"><a href="assets/comparison/tall_buildings_autostitch.jpeg"><img src="assets/comparison/tall_buildings_autostitch.jpeg" width="132" alt="Tall buildings, AutoStitch"></a></td>
    <td align="center"><a href="assets/comparison/tall_buildings_opencv.jpeg"><img src="assets/comparison/tall_buildings_opencv.jpeg" width="200" alt="Tall buildings, OpenCV Stitcher"></a></td>
    <td align="center"><a href="assets/comparison/tall_buildings_openpano.jpeg"><img src="assets/comparison/tall_buildings_openpano.jpeg" width="170" alt="Tall buildings, OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>UCSB4 (about 350°)</b>, 14 images. OpenPano: the panorama is broken into distorted parts. OpenCV Stitcher: the uncovered gap cuts off a piece at the right end.</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/comparison/ucsb4_autopanostitch.jpeg"><img src="assets/comparison/ucsb4_autopanostitch.jpeg" width="200" alt="UCSB4 (about 350°), AutoPanoStitch"></a></td>
    <td align="center"><a href="assets/comparison/ucsb4_autostitch.jpeg"><img src="assets/comparison/ucsb4_autostitch.jpeg" width="200" alt="UCSB4 (about 350°), AutoStitch"></a></td>
    <td align="center"><a href="assets/comparison/ucsb4_opencv.jpeg"><img src="assets/comparison/ucsb4_opencv.jpeg" width="200" alt="UCSB4 (about 350°), OpenCV Stitcher"></a></td>
    <td align="center"><a href="assets/comparison/ucsb4_openpano.jpeg"><img src="assets/comparison/ucsb4_openpano.jpeg" width="94" alt="UCSB4 (about 350°), OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>Tiburon beach pier (360°)</b>, 23 images. OpenCV Stitcher: a ragged black gap and blurred seams.</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/comparison/tiburon_beach_pier_1_autopanostitch.jpeg"><img src="assets/comparison/tiburon_beach_pier_1_autopanostitch.jpeg" width="200" alt="Tiburon beach pier (360°), AutoPanoStitch"></a></td>
    <td align="center"><a href="assets/comparison/tiburon_beach_pier_1_autostitch.jpeg"><img src="assets/comparison/tiburon_beach_pier_1_autostitch.jpeg" width="200" alt="Tiburon beach pier (360°), AutoStitch"></a></td>
    <td align="center"><a href="assets/comparison/tiburon_beach_pier_1_opencv.jpeg"><img src="assets/comparison/tiburon_beach_pier_1_opencv.jpeg" width="200" alt="Tiburon beach pier (360°), OpenCV Stitcher"></a></td>
    <td align="center"><a href="assets/comparison/tiburon_beach_pier_1_openpano.jpeg"><img src="assets/comparison/tiburon_beach_pier_1_openpano.jpeg" width="200" alt="Tiburon beach pier (360°), OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>Mountain 3</b>, 4 images. OpenCV Stitcher: the panorama is strongly stretched sideways.</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/comparison/mountain_3_autopanostitch.jpeg"><img src="assets/comparison/mountain_3_autopanostitch.jpeg" width="200" alt="Mountain 3, AutoPanoStitch"></a></td>
    <td align="center"><a href="assets/comparison/mountain_3_autostitch.jpeg"><img src="assets/comparison/mountain_3_autostitch.jpeg" width="200" alt="Mountain 3, AutoStitch"></a></td>
    <td align="center"><a href="assets/comparison/mountain_3_opencv.jpeg"><img src="assets/comparison/mountain_3_opencv.jpeg" width="200" alt="Mountain 3, OpenCV Stitcher"></a></td>
    <td align="center"><a href="assets/comparison/mountain_3_openpano.jpeg"><img src="assets/comparison/mountain_3_openpano.jpeg" width="200" alt="Mountain 3, OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>Hanging Temple</b>, 2 images. AutoStitch: the panorama is steeply tilted. OpenCV Stitcher: the panorama is distorted beyond recognition. OpenPano: no result.</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/comparison/hanging_autopanostitch.jpeg"><img src="assets/comparison/hanging_autopanostitch.jpeg" width="200" alt="Hanging Temple, AutoPanoStitch"></a></td>
    <td align="center"><a href="assets/comparison/hanging_autostitch.jpeg"><img src="assets/comparison/hanging_autostitch.jpeg" width="143" alt="Hanging Temple, AutoStitch"></a></td>
    <td align="center"><a href="assets/comparison/hanging_opencv.jpeg"><img src="assets/comparison/hanging_opencv.jpeg" width="200" alt="Hanging Temple, OpenCV Stitcher"></a></td>
    <td align="center">No result</td>
  </tr>
  <tr>
    <td colspan="4"><b>ZirconBSE (microscope scan)</b>, 4 images. AutoStitch: only part of the scan is stitched. OpenCV Stitcher: the scan is badly distorted, with overlapping grains. OpenPano: no result.</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/comparison/zircon_bse_autopanostitch.jpeg"><img src="assets/comparison/zircon_bse_autopanostitch.jpeg" width="200" alt="ZirconBSE (microscope scan), AutoPanoStitch"></a></td>
    <td align="center"><a href="assets/comparison/zircon_bse_autostitch.jpeg"><img src="assets/comparison/zircon_bse_autostitch.jpeg" width="200" alt="ZirconBSE (microscope scan), AutoStitch"></a></td>
    <td align="center"><a href="assets/comparison/zircon_bse_opencv.jpeg"><img src="assets/comparison/zircon_bse_opencv.jpeg" width="200" alt="ZirconBSE (microscope scan), OpenCV Stitcher"></a></td>
    <td align="center">No result</td>
  </tr>
  <tr>
    <td colspan="4"><b>Faculty of Arts and Design I (360°)</b>, 56 images. OpenCV Stitcher: the left side is misplaced, with ground above the sky. OpenPano: no result.</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/comparison/faculty_of_arts_and_design_1_autopanostitch.jpeg"><img src="assets/comparison/faculty_of_arts_and_design_1_autopanostitch.jpeg" width="200" alt="Faculty of Arts and Design I (360°), AutoPanoStitch"></a></td>
    <td align="center"><a href="assets/comparison/faculty_of_arts_and_design_1_autostitch.jpeg"><img src="assets/comparison/faculty_of_arts_and_design_1_autostitch.jpeg" width="200" alt="Faculty of Arts and Design I (360°), AutoStitch"></a></td>
    <td align="center"><a href="assets/comparison/faculty_of_arts_and_design_1_opencv.jpeg"><img src="assets/comparison/faculty_of_arts_and_design_1_opencv.jpeg" width="200" alt="Faculty of Arts and Design I (360°), OpenCV Stitcher"></a></td>
    <td align="center">No result</td>
  </tr>
  <tr>
    <td colspan="4"><b>Baker Beach (360°)</b>, 20 images. OpenCV Stitcher: parts of the horizon are misplaced, with visible seams. OpenPano: no result.</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/comparison/baker_beach_autopanostitch.jpeg"><img src="assets/comparison/baker_beach_autopanostitch.jpeg" width="200" alt="Baker Beach (360°), AutoPanoStitch"></a></td>
    <td align="center"><a href="assets/comparison/baker_beach_autostitch.jpeg"><img src="assets/comparison/baker_beach_autostitch.jpeg" width="200" alt="Baker Beach (360°), AutoStitch"></a></td>
    <td align="center"><a href="assets/comparison/baker_beach_opencv.jpeg"><img src="assets/comparison/baker_beach_opencv.jpeg" width="200" alt="Baker Beach (360°), OpenCV Stitcher"></a></td>
    <td align="center">No result</td>
  </tr>
  <tr>
    <td colspan="4"><b>Bridge</b>, 2 images. OpenCV Stitcher: no result. OpenPano: the panorama is badly distorted.</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/comparison/bridge_autopanostitch.jpeg"><img src="assets/comparison/bridge_autopanostitch.jpeg" width="200" alt="Bridge, AutoPanoStitch"></a></td>
    <td align="center"><a href="assets/comparison/bridge_autostitch.jpeg"><img src="assets/comparison/bridge_autostitch.jpeg" width="200" alt="Bridge, AutoStitch"></a></td>
    <td align="center">No result</td>
    <td align="center"><a href="assets/comparison/bridge_openpano.jpeg"><img src="assets/comparison/bridge_openpano.jpeg" width="200" alt="Bridge, OpenPano"></a></td>
  </tr>
  <tr>
    <td colspan="4"><b>Prague (flat map)</b>, 2 images. OpenCV Stitcher: no result. OpenPano: the map is bent and distorted.</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/comparison/prague_autopanostitch.jpeg"><img src="assets/comparison/prague_autopanostitch.jpeg" width="84" alt="Prague (flat map), AutoPanoStitch"></a></td>
    <td align="center"><a href="assets/comparison/prague_autostitch.jpeg"><img src="assets/comparison/prague_autostitch.jpeg" width="88" alt="Prague (flat map), AutoStitch"></a></td>
    <td align="center">No result</td>
    <td align="center"><a href="assets/comparison/prague_openpano.jpeg"><img src="assets/comparison/prague_openpano.jpeg" width="200" alt="Prague (flat map), OpenPano"></a></td>
  </tr>
</table>

## Conclusion

All four programs handle ordinary sets with good overlap, such as Grand Canyon and Rainier. They differ on the harder sets: 360° panoramas, flat scans, parallax and sets of only a few images.

* **AutoPanoStitch** gives a complete, usable panorama for every set in the table, including the flat scans and 360° panoramas. It is not perfect: large sets are slow to align, and difficult sets can still show artifacts. For example, its panorama of the Yellowstone 2 set (not shown) slopes down to the right. See [Known issues](#known-issues).
* **AutoStitch** is the closest to AutoPanoStitch in these examples and also handles most of the flat scans. Its main problems are tilted panoramas (Stanford 1, Hanging Temple), blurred objects where there is parallax (Timestep 1) and failures on some 360° sets (CMU0, CMU2, University of Washington).
* **OpenCV Stitcher** keeps close objects sharp (Timestep 1) and the horizon level (Stanford 1). Its main problems are misplaced or repeated parts (Half Dome, Newspaper, Baker Beach) and visible changes in brightness (University of Washington).
* **OpenPano** works well on ordinary sets and on some 360° sets (NSH, Tiburon beach pier). On the harder sets, it often gives a badly distorted panorama or no result, and close objects can appear several times (Timestep 1).

In these examples, AutoPanoStitch is the most reliable of the four. They were chosen to show differences, so they do not measure how often each program fails, and other settings or versions may give different results.

# Requirements

* MATLAB (developed and tested with R2025b)
* Computer Vision Toolbox
* Image Processing Toolbox
* Parallel Computing Toolbox
* Statistics and Machine Learning Toolbox

# Run command

Run `main.m` in the `Procedural Program` folder. Before the first run, set these in `inputs.m`:

* `folderPath`: the folder that contains your image sets, with one subfolder per set.
* `folderName`: leave it empty (`''`) to stitch every set in `folderPath`.
* `input.imageSaveFolder`: the folder for the finished panoramas. It is created if it does not exist.

By default, panoramas are saved to that folder and not shown on the screen. Set `input.displayPanoramas = true` to show them, and `input.imageWrite = false` to stop saving them. A second copy with the image numbers and outlines is saved as well; set `input.showPanoramaImgsNums` and `input.showCropBoundingBox` to `false` to skip it.

You can download the whole Generic folder datasets in [AutoPanoStitch Stitching Datasets Compilation](https://1drv.ms/f/s!AlFYM4jwmzqrtaBpxVMpJegvN9QVZw?e=UIaYug).

Features can be matched in two ways:

* Global (`input.matchFeaturesPairwise = 0`): matches the features of all images together, as in AutoStitch. `input.k` applies only to this mode. It uses compiled MEX files for 64-bit Windows and needs `opencv_world4120.dll`. The DLL (about 61 MB, from [OpenCV 4.12.0](https://github.com/opencv/opencv/releases/tag/4.12.0)) is in `Procedural Program/mex` and is stored with [Git LFS](https://git-lfs.com):
  * Cloning: install Git LFS before you clone. In an existing clone, run `git lfs install` and then `git lfs pull`.
  * Downloading a ZIP file: check the size of `opencv_world4120.dll` in `Procedural Program/mex`. It should be about 61 MB. If it is only about 130 bytes, it is a placeholder: download the DLL from the assets of [release 3.2.3](https://github.com/preethamam/AutomaticPanoramicImageStitching-AutoPanoStitch-MATLAB/releases/tag/3.2.3) and replace the placeholder with it.
* Pairwise (`input.matchFeaturesPairwise = 1`, default): matches the images pair by pair and needs no extra files. Use it on macOS and Linux, or if you do not want to download the DLL.

Below is the full `inputs.m` with its default values. Apart from the folders, you can keep the defaults and change them only if needed.

```matlab
%% Inputs
%--------------------------------------------------------------------------
% I/O

% Folder path
if ismac
    % Code to run on Mac platform
    folderPath = '../../../../../../../Team Work/Team CrackSTITCH/Datasets/Generic';
elseif isunix
    % Code to run on Linux platform
    folderPath = '../../../../../../../Team Work/Team CrackSTITCH/Datasets/Generic';
elseif ispc
    % Code to run on Windows platform
    folderPath = '..\..\..\..\..\..\Team Work\Team CrackSTITCH\Datasets\Generic';
else
    disp('Platform not supported')
end

% Folder name that consists of the images set
folderName = '';
input.imageSaveFolder = '..\..\..\..\..\..\Team Work\Team CrackSTITCH\Results\AutoPanoStitch\Spherical 1 - MyTforms Maxmatches 300 MaxIter 100 Fglobal';

%% Inputs 2
%--------------------------------------------------------------------------
% Parallel workers
input.numCores = str2double(getenv('NUMBER_OF_PROCESSORS')); % Number of cores for parallel processing
input.poolType = 'numcores';                                 % 'numcores' | 'Threads'

%% Inputs 3
% Pre-processing
input.imageAutoOrientation = true;                      % Detect and fix image orientation based on EXIF data 
                                                        % false - off | true - on

% Feature extraction (SIFT recommended as you get large number of consistent features)
input.detector = 'SIFT';                                % 'SIFT' | 'vl_SIFT' | 'HARRIS' | 'FAST' | 'SURF' | 'BRISK' | 'ORB' | 'KAZE'
                                                        % Non-binary: 'SIFT' | 'vl_SIFT' | 'SURF' | 'KAZE'
                                                        % Binary: 'HARRIS' | 'FAST' | 'BRISK' | 'ORB'
input.Sigma = 1.6;                                      % Sigma of the Gaussian (1.4142135623)
input.NumLayersInOctave = 4;                            % Number of layers in each octave -- SIFT only
input.ContrastThreshold = 0.00133;                      % Contrast threshold for selecting the strongest features,
                                                        % specified as a non-negative scalar in the range [0,1].
                                                        % The threshold is used to filter out weak features in
                                                        % low-contrast regions of the image. -- SIFT only
input.EdgeThreshold = 6;                                % Edge threshold, specified as a non-negative scalar greater than or equal to 1.
                                                        % The threshold is used to filter out unstable edge-like features  -- SIFT only

% Features matching
input.k = 10;                                           % Brown-Lowe uses k=4 (use many for some similar looking grayscale images)
input.BFMatch = 0;                                      % Brute-force matcher for the binary features in global feature matching
input.matchFeaturesPairwise = 1;                        % Match features by pairwise images (1 - true) or globally (0 - false)
input.useMATLABFeatureMatch = 1;                        % Use MATLAB default pairwise matchFeatures function: 0-off | 1-on (very fast)
input.Matchingmethod = 'Approximate';                   % 'Exhaustive' (default) | 'Approximate'
input.ApproxFloatNNMethod = 'subsetpdist2';             % Nearset neighbor finding methods: 'pca2nn' 'subsetpdist2'; 'kdtree'
                                                        % Speed: fast | slow | super slow
                                                        % Accuracy: ordinary | very accurate | very accurate
input.Matchingthreshold = 1.5;                          % 10.0 or 1.0 (default) | percent value in the range (0, 100] | depends on

                                                        % binary and non-binary features. 
                                                        % Default: 3.5. Increase this to >= 10 for binary features
input.Ratiothreshold = 0.6;                             % ratio in the range (0,1]

% Image matching                                        (RANSAC/MLESAC) MLESAC - recommended
input.useMATLABImageMatching = 0;                       % Use MATLAB default estgeotform2d function: 0-off | 1-on
input.imageMatchingMethod = 'ransac';                   % 'ransac' | 'mlesac'. RANSAC or MLESAC. Both gives consistent matches.
                                                        % MLESAC - recommended. As it has some tight bounds and validation checks.
input.mBrownLowe = 6;                                   % Potential image matches (Brown-Lowe use m = 6)

% RANSAC execution time for projective case is ~1.35 times higher than MLESAC.
input.maxIter = 1000;                                   % RANSAC/MLESAC maximum iterations
input.maxDistance = 3.5;                                % Maximum distance (pixels) increase this to get more matches. Default: 1.5
                                                        % For large image RANSAC/MLESAC requires maxDistance 1-3+ pixels
                                                        % more than the default value of 3.5 pixels.
input.inliersConfidence = 99.9;                         % Inlier confidence [0, 100]
input.showAdjacencyGraph = false;                       % Display image matching graph

% Bundle adjustment (BA)
input.maxIterLM = 100;                                  % Maximum Levenberg-Marquardt iterations
input.lambda = 1e-3;                                    % Initial damping factor for LM
input.sigmaHuber = 2.0;                                 % Huber loss function standard deviation
input.verboseLM = false;                                % true - display LM iterations | false - silent
input.verboseInitRKf = false;                           % true - display initialize R, K an f module outputs | false - silent
input.focalEstimateMethod = 'shumSzeliskiOneHPaper';    % 'wConstraint' (higher sometimes)
                                                        % 'shumSzeliskiOneHPaper' (stable)
input.residualOneDirection = false;                     % false - two-directional residuals | true - one-directional residuals
input.MaxMatches = 500;                                 % Maximum matches to consider
                                                        % 300 to 500 (500 sweet spot) | Inf for all

% Panorama straightening
input.straightenPanoramas = true;                       % true = auto mode | false = off
input.straighteningUpangleT = [60, 60, 105];            % Up angle thresholds
input.straighteningThetaT = 90;                         % Rotation angle threshold

% Camera motion and projection
input.cameraMotion = 'auto';                            % How the camera moved between the images:
                                                        % 'auto'              - rotating, or the best of the four flat motions if a flat scan is detected
                                                        % 'rotating'          - camera turns on the spot (3 angles and focal length)
                                                        %                       (perspective: use with panoramaProjection = "planar")
                                                        % 'planar'            - also Similarity. Flat scene: shift, rotation and scale (collage)
                                                        % 'planarSkew'        - also Affine. As 'planar', with skew and unequal scale
                                                        % 'planarPerspective' - also Projective, Homography. As 'planarSkew', with perspective (camera tilts)
                                                        % 'translation'       - also Shift only. Flat scene: images are moved, not changed (reposition)
                                                        % The four flat motions ignore the projection and straightening
input.panoramaProjection = "auto";                      % How the panorama of a rotating camera is drawn:
                                                        % "auto"                  - chosen from the angles that the images cover: planar up to
                                                        %                           45 deg from the center in each direction, cylindrical if wider,
                                                        %                           spherical if also over 45 deg above or below the horizon
                                                        % "all"                   - every projection below, one file each; a flat scan is saved once
                                                        % "planar"                - also Perspective, Rectilinear. Straight lines stay straight; below 180 deg
                                                        % "cylindrical"           - wide panoramas, up to 360 deg
                                                        % "spherical"             - also Equirectangular. Wide and tall panoramas, up to 360 x 180 deg
                                                        % "equirectangular"       - same picture as "spherical"
                                                        % "stereographic"         - round, seen from an input image; below 360 deg
                                                        % "mercator"              - wide and tall panoramas, up to 85 deg above and below the horizon
                                                        % "vedutismo"             - also Panini. Streets and interiors, up to 240 deg; vertical lines stay straight
                                                        % "fisheye"               - also Full frame fisheye. Round, up to 360 deg
                                                        % "orthographic"          - globe, up to 180 deg
                                                        % "transverseCylindrical" - tall panoramas, up to 160 deg wide
                                                        % "transverseSpherical"   - also Transverse equirectangular. Tall panoramas, up to 180 deg wide
                                                        % "transverseMercator"    - tall panoramas, up to 170 deg wide
                                                        % "transverseVedutismo"   - also Transverse Panini. Towers; horizontal lines stay straight
                                                        % "circularFisheye"       - also Circular fisheye. Same picture as "fisheye"
                                                        % "stereographicDown"     - also Stereographic down. Looking straight down
                                                        % "littlePlanet"          - also Little Planet, 300 deg Stereographic. Same picture as "stereographicDown"
                                                        % "cubeFace"              - also Cube face, 90 deg Rectilinear. Same picture as "planar"
                                                        % "fullSphere"            - also 360 x 180 deg Equirectangular. Same picture as "spherical"
                                                        % Several at once: ["planar", "cylindrical", "spherical"]

% Gain compensation
input.gainCompensation = 1;                             % 1 - on | 0 - off
input.sigmaN = 10;                                      % Standard deviations of the normalised intensity error
input.sigmag = 0.1;                                     % Standard deviations of the gain

% Blending
input.blending = 'multiband';                           % 'multiband' | 'linear' | 'none'
input.bands = 3;                                        % bands (2 - 6 is enough); seamFinder = 'none' only
input.MBBsigma = 1;                                     % Multi-band Gaussian sigma; seamFinder = 'none' only
input.seamFinder = 'graphcut';                          % Multiband only: how overlapping images are combined
                                                        % 'graphcut' - one image per pixel, seams where images agree (no ghosting)
                                                        % 'none'     - weighted average of all images (uses bands and MBBsigma)
input.seamBands = 7;                                    % 'graphcut' only: bands (5 - 7); more bands hide brightness steps better
input.seamBase = 'seam';                                % 'graphcut' only: overall brightness (coarsest band) across the seams
                                                        % 'seam'    - blend near the seams only
                                                        % 'feather' - blend over the whole overlap (strong vignetting, little parallax)
input.blockGains = true;                                % 'graphcut' only: gain per image block, reduces vignetting. true | false

% Rendering panorama
input.heightLimit = 800;                                % Largest image height for the alignment in pixels | Inf - no limit (full size images)
input.widthLimit = 800;                                 % Largest image width for the alignment in pixels | Inf - no limit (full size images)
                                                        % Larger images are reduced to fit both; both Inf - original size
input.renderFullSize = false;                           % Images used for the panorama: true - original images, full size
                                                        % false - reduced images, small and fast
input.panoramaScale = 100;                              % Panorama size in percent of the full size (1 - 100)
input.maxPanoramaWidth = Inf;                           % Largest panorama width in pixels | Inf - no limit
input.maxPanoramaHeight = Inf;                          % Largest panorama height in pixels | Inf - no limit
                                                        % The smallest of the three sizes is used; the aspect ratio is kept.
                                                        % Planar, stereographic and vedutismo panoramas of a rotating camera never exceed 50 MP
input.maxGPUs = Inf;                                    % Largest number of GPUs that render together | Inf - all | 1 - one GPU
                                                        % Only large panoramas use several GPUs; the result is the same
input.planarView = 'center';                            % Planar projection view direction:
                                                        % 'center'    - middle of the panorama (least stretch at the edges)
                                                        % 'minCanvas' - input image that gives the smallest canvas
                                                        % 'reference' - reference image from the bundle adjustment
input.fullPlanarPanorama = true;                        % Planar projection height: true - full panorama (keeps the flared corners)
                                                        % false - crop to about 1.2x the scene height (PTGui-like framing)
input.planarWideAction = 'cylindrical';                 % Planar projection of a panorama of 180 deg or more (does not fit on a plane)
                                                        % 'cylindrical' - warn and render cylindrical | 'warn' - warn and render planar anyway

% Post-processing
input.canvasColor = 'black';                            % Panorama canvas color 'black' | 'white'
input.blackRange = 0;                                   % Minimum dark pixel value to crop panaroma
input.whiteRange = 250;                                 % Minimum bright pixel value to crop panaroma
input.showKeypointsPlot = 0;                            % Display keypoints plot (parfor suppresses this flag, so no use)
input.displayPanoramas = false;                         % Display panoramas in figure
input.showPanoramaImgsNums = true;                     % Draw the image numbers on the annotated panorama 0 | 1 (slow on very large panoramas)
input.showCropBoundingBox = true;                      % Draw the image outlines on the annotated panorama, and the crop box in the figure 0 | 1
input.cropPanorama = false;                             % Crop panorama image 0 | 1
input.imageWrite = true;                                % Write panorama image to disk 0 | 1
input.imageFormat = 'jpg';                              % Format of the saved panoramas: 'jpg' (fast, small) | 'png' (lossless, slow)
                                                        % | 'tif' (lossless, fast, large)
input.jpegQuality = 95;                                 % 'jpg' only: quality 0 - 100
input.writeCommandWindowOutput = true;                  % Write command window output to a file 0 | 1
```

# Note

This program produces the projections listed below. The inputs for feature extraction, matching and image matching should be selected. Image pairs are always matched with a projective transform, which fits every camera motion. The camera model is chosen later, in the bundle adjustment: rotating cameras use the SO(3) formulation (rotation and focal length), which works well for `planar`, `cylindrical` and `spherical` panoramas. It does not fit flat scenes such as flatbed scans or whiteboards, so these have their own bundle adjustment. Choose the model with `input.cameraMotion`.

`input.cameraMotion` tells how the camera moved between the images. The choices match the camera motions of Microsoft Image Composite Editor (ICE) and Adobe Photoshop:

| `input.cameraMotion`  | Image Composite Editor        | Model                                             | Use it for                                  | Changes to each image                                                  |
| ----------------------- | ------------------------------ | ------------------------------------------------- | ------------------------------------------- | ---------------------------------------------------------------------- |
| `'auto'` (default)    | Auto-detect                    | Rotation, or one of the planar models below       | Mixed image sets                            | Rotating camera, or the best planar motion if a flat scan is detected |
| `'rotating'`          | Rotating motion                | Rotation and focal length                         | Camera turned on the spot                   | Rotation and focal length                                              |
| `'planar'`            | Planar motion                  | Similarity / Collage (Photoshop)                 | Flatbed scans, microscope images, collages  | Shift, rotation, scale                                                 |
| `'planarSkew'`        | Planar motion with skew        | Affine                                            | Scans with unequal scale or shear           | As above, with skew                                                    |
| `'planarPerspective'` | Planar motion with perspective | Projective (homography)                           | Walls, floors and whiteboards taken by hand | As above, with perspective                                             |
| `'translation'`       | -                              | Translation (shift only) / Reposition (Photoshop) | Images that must not be rotated or scaled   | Shift only                                                             |

With `'auto'`, a flat scan is aligned with all four planar motions. The Bayesian information criterion (BIC) chooses between them: more parameters must improve the fit clearly, otherwise the simpler motion is used. The scores are printed. The rotation model is kept if the planar solution is degenerate. If you choose `'planarPerspective'` or `'planarSkew'` and the result is degenerate, the next simpler planar model is used and a message is printed. Flat panoramas ignore the projection and are not straightened. Their file name still starts with the chosen projection, followed by the camera motion, e.g. `spherical_planarSkew_1_1_<set name>.jpg`.

`input.panoramaProjection` sets the projection of a rotating camera. For a flat perspective view, use `input.cameraMotion = 'rotating'` with `input.panoramaProjection = "planar"`. `"auto"` (default) chooses from the angles that the images cover: planar if everything lies within 45 degrees of the center in each direction, cylindrical if the panorama is wider, and spherical if it also reaches more than 45 degrees above or below the horizon. Flat scenes are saved as planar.

These projections are available. `"all"` renders every one of them. Other programs use the names in the second column:

| `input.panoramaProjection` | Other names                          | Shows                                                                           |
| ---------------------------- | ------------------------------------ | ------------------------------------------------------------------------------- |
| `"planar"`                 | Perspective, Rectilinear             | Straight lines stay straight; below 180 degrees                                 |
| `"cylindrical"`            |                                      | Vertical lines stay straight; up to 360 degrees wide                            |
| `"spherical"`              | Equirectangular                      | Any panorama, up to 360 x 180 degrees                                           |
| `"equirectangular"`        |                                      | The same as `"spherical"`                                                     |
| `"stereographic"`          |                                      | Round, seen from an input image; below 360 degrees                              |
| `"mercator"`               |                                      | Between cylindrical and spherical; up to 85 degrees above and below the horizon |
| `"vedutismo"`              | Panini                               | Wide views with little stretch; up to 120 degrees to each side                  |
| `"fisheye"`                | Full frame fisheye                   | Everything, round; up to 180 degrees from the center                            |
| `"circularFisheye"`        | Circular fisheye                     | The same as `"fisheye"`                                                       |
| `"orthographic"`           |                                      | As a globe seen from afar; up to 90 degrees from the center                     |
| `"transverseCylindrical"`  |                                      | `"cylindrical"` for tall panoramas; up to 80 degrees left and right           |
| `"transverseSpherical"`    | Transverse equirectangular           | `"spherical"` for tall panoramas                                              |
| `"transverseMercator"`     |                                      | `"mercator"` for tall panoramas; up to 85 degrees left and right              |
| `"transverseVedutismo"`    | Transverse Panini                    | `"vedutismo"` for tall panoramas                                              |
| `"stereographicDown"`      | Stereographic down                   | Looking straight down                                                           |
| `"littlePlanet"`           | Little Planet, 300 deg Stereographic | The same as `"stereographicDown"`                                             |
| `"cubeFace"`               | Cube face, 90 deg Rectilinear        | The same as `"planar"`                                                        |
| `"fullSphere"`             | 360 x 180 deg Equirectangular        | The same as `"spherical"`                                                     |

A warning is printed when a projection leaves out parts of the images. Every panorama ends at the outermost image pixels, so the names that stand for a fixed frame in other programs give the same picture as the projection itself.

A `planar` projection cannot show a panorama that spans 180 degrees or more. By default, such panoramas are rendered as `cylindrical` with a warning (see `input.planarWideAction`). Use `input.planarView` and `input.fullPlanarPanorama` to control the view direction and the height of the planar canvas.

The program can recognize multiple panoramas in one image set. This work is in progress; further improvements, such as better runtime speed optimization will be made in the future.

Based on the extensive tests on the [AutoPanoStitch Stitching Datasets Compilation](https://1drv.ms/f/s!AlFYM4jwmzqrtaBpxVMpJegvN9QVZw?e=UIaYug) datasets, AutoPanoStitch's robustness and stability to stitch images are comparable to AutoStitch or Microsoft Image Composite Editor, which automatically stitches challenging panoramas. The bundle adjustment has been rewritten for better runtime and robustness (see [Version history](#version-history)). Lastly, on many occasions, PTGui, OpenPano, and OpenCV's stitching module fail to stitch autonomously.

# Bundle adjustment compared with Brown and Lowe

The bundle adjustment (`bundleAdjustmentRKfFast`) is based on Section 4 of [Brown and Lowe (2007)](https://link.springer.com/article/10.1007/s11263-006-0002-3). The camera model, error function and solver are the same. The initialization, rotation update and step control are modified to make it more robust, mainly for wide and 360-degree panoramas.

**Same as the paper**

| Topic                      | Paper and AutoPanoStitch                                                                         |
| -------------------------- | ------------------------------------------------------------------------------------------------ |
| Camera parameters          | Three rotation angles and one focal length per image, [θ1,θ2,θ3,f]                            |
| Residual (Eq. 14-15)       | Distance between a feature and its match projected from the other image, measured in both images |
| Error function (Eq. 16-17) | Sum of Huber errors over all matching image pairs, with σ = 2 pixels for the final solution     |
| Solver (Eq. 18-19)         | Levenberg-Marquardt, damped with σ_θ = π/16 and σ_f = mean focal length / 10                 |
| Linear system (Eq. 24-25)  | Built directly from the image pairs, without forming the full Jacobian                           |
| Order of images            | Added one by one, best match first, with all cameras optimized after each addition               |

**Different from the paper**

| Topic                           | Paper                                      | AutoPanoStitch                                                                                                         |
| ------------------------------- | ------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------- |
| Rotation of a new image         | Copied from the best matching image        | Fitted to the matches with all images already added (the focal length is copied, as in the paper)                      |
| Huber σ while images are added | Infinite                                   | 2 pixels (`input.sigmaHuber`)                                                                                        |
| Rotation update                 | Derivative of the rotation vector (Eq. 23) | Small rotation multiplied onto the current one, with its exact derivative                                              |
| Reference image                 | Not described as fixed                     | Rotation is fixed, only the focal length is optimized                                                                  |
| Matches used                    | All consistent matches                     | Limited per image pair by `input.MaxMatches` (`Inf` uses all)                                                      |
| Accepted steps                  | The error must decrease                    | In addition, no focal length may change by more than a factor of 2, and no more points may fall behind a camera        |
| Camera moving over a flat scene | Not covered                                | Detected automatically, switches to the planar model with the best BIC (`input.cameraMotion = 'auto'`), or chosen by the user |

The `'PaperExact'` option of `bundleAdjustmentRKfFast` (`false` by default) uses the paper's choices for the first four differences. It is meant for comparison only, because it can fail on wide and 360-degree panoramas.

# Image stitching/panorama datasets

Creating image stitching datasets takes a lot of time and effort. During my Ph.D. days, I tried to compile datasets that were comprehensive to have `planar`, `cylindrical`, `spherical`, and full view `360 x 180-degree` panoramas. These datasets posed a real challenge to the automatic stitching method. If all these datasets are stitched well, it definitely shows the robustness of your stitching method.

All these datasets are public! Some of them were from my Ph.D. studies (especially on cracks) and most of them were downloaded from the internet. I do not remember the individual names of the dataset providers. But I acknowledge their work and I am thankful to all of them! I hope you appreciate their efforts in making these datasets public to advance the research!

Below are some samples from the datasets. There are 150+ `panorama` or `image stitching/registration` datasets in total. You can download them in [AutoPanoStitch Stitching Datasets Compilation](https://1drv.ms/f/s!AlFYM4jwmzqrtaBpxVMpJegvN9QVZw?e=UIaYug). Please note that this dataset compilation is more aligned towards the qualitative analysis of the image stitching problem. For quantitative analaysis, I recommend using [Quantitative Image Stitching Datasets](https://github.com/visionxiang/Image-Stitching-Dataset). If I come across any interesting and challenging datasets, I will expand this compilation.

| Type         | Images                                                                 |
| ------------ | ---------------------------------------------------------------------- |
| CMU          | ![dataset_samples_CMU0](assets/dataset_samples_CMU0.png)               |
| Grand Canyon | ![dataset_samples_grandcanyon](assets/dataset_samples_grandcanyon.png) |
| Shanghai     | ![dataset_samples_shanghai](assets/dataset_samples_shanghai.png)       |
| UCSB         | ![dataset_samples_ucsb4](assets/dataset_samples_ucsb4.png)             |
| Yellowstone  | ![dataset_samples_yellowstone](assets/dataset_samples_yellowstone.png) |
| Rio          | ![dataset_samples_rio](assets/dataset_samples_rio.png)                 |

## Known issues

1. **Large image sets are slow to align.** Bundle adjustment is vectorized but incremental: images are added one at a time, and all cameras are optimized again after each one. The bundle adjusters of PTGui and AutoStitch are faster, but they cannot be customized.
2. **The feature matching written from scratch is slower than MATLAB's.** This applies to pairwise matching with `input.useMATLABFeatureMatch = 0`. The default settings (`input.matchFeaturesPairwise = 1` and `input.useMATLABFeatureMatch = 1`) use MATLAB's faster `matchFeatures`.
3. **Difficult image sets can still show artifacts.** The artifacts that earlier releases left in about 6-8% of the panoramas from the [AutoPanoStitch Stitching Datasets Compilation](https://1drv.ms/f/s!AlFYM4jwmzqrtaBpxVMpJegvN9QVZw?e=UIaYug) are fixed. These can still cause artifacts in difficult image sets:
   * Parallax: when the camera moves between the shots, near and far objects shift by different amounts, and no homography or rotation-only camera model can align both. Objects then look broken at the seams or, with `input.seamFinder = 'none'`, appear twice.
   * Lens distortion: it is not modelled, so small misalignments can remain.
   * Few or wrong matches: they give a poor starting point for the focal lengths and rotations, and the bundle adjustment can settle on a wrong solution. Aligning at a higher resolution (`input.heightLimit`, `input.widthLimit`) can help, but it is slower and does not always find more matches.
4. **Results depend on the matching functions.** MATLAB's `matchFeatures` and `estgeotform2d` are stricter and usually keep fewer matches than the functions written from scratch, so image pairs can stay weakly connected or unconnected. If a panorama is distorted or incomplete, try the other setting of `input.useMATLABFeatureMatch` (pairwise matching only) and `input.useMATLABImageMatching`.
5. **Results can differ between runs.** RANSAC and MLESAC pick matches at random. Occasionally, a set with weak overlaps is split or loses an image in one run and not in the next. Run it again, or increase `input.maxIter`.
6. **Low-contrast scans can lose images** with pairwise matching, because `input.Matchingthreshold = 1.5` is strict. Try a higher value, e.g. 5 or 100.
7. **Global matching of binary features** (e.g. BRISK or ORB) can stop with the error "Array indices must be positive". Set `input.BFMatch = 1` to avoid it.
8. **White image borders can leave dark bands** along the seams when `input.seamFinder = 'graphcut'`. Crop the borders from the images, or use `input.seamFinder = 'none'`.

## Version history

* [AutoPanoStitch release 3.4.1](https://github.com/preethamam/AutomaticPanoramicImageStitching-AutoPanoStitch-MATLAB/releases/tag/3.4.1):
  * The README compares AutoPanoStitch with AutoStitch, the OpenCV Stitcher and OpenPano on 22 image sets, with a conclusion for each program. The code is unchanged since release 3.4.0.
* [AutoPanoStitch release 3.4.0](https://github.com/preethamam/AutomaticPanoramicImageStitching-AutoPanoStitch-MATLAB/releases/tag/3.4.0):
  * `input.cameraMotion = 'auto'` chooses the planar motion of a flat scan with the Bayesian information criterion (BIC): `'translation'`, `'planar'`, `'planarSkew'` or `'planarPerspective'`. Before, it always used `'planarPerspective'`, which made images drift in size on scans without perspective, such as microscope strips. File names contain the chosen motion.
  * `input.cameraMotion = 'auto'` detects flat scans more reliably: the limit for focal length / image size is 4 instead of 5. A narrow panorama of a rotating camera with a long lens (about 145 mm or more, full-frame equivalent) can be taken for a flat scan. Use `'rotating'` for it.
  * `estimateTransformationRANSAC` restores the previous warning state instead of turning all MATLAB warnings on.
* [AutoPanoStitch release 3.3.0](https://github.com/preethamam/AutomaticPanoramicImageStitching-AutoPanoStitch-MATLAB/releases/tag/3.3.0):
  * `input.cameraMotion` replaces `input.AutoPlanar` and adds planar models with fewer parameters: `'planar'`, `'planarSkew'` and `'translation'`. Use `'auto'` for `input.AutoPlanar = true` (the results are the same) and `'rotating'` for `false`.
  * `input.transformationType` is removed. Image pairs are always matched with a projective transform, as with the previous default. Choose the model of a flat scene with `input.cameraMotion`.
  * The file names of saved panoramas contain the camera motion instead of the transformation type, e.g. `spherical_rotating_1_1_<set name>.jpg`. With `'auto'`, it is the detected motion. Existing files are not replaced.
  * `input.panorama2DisplaynSave` is renamed to `input.panoramaProjection`. The values are the same. If you use your own `inputs.m`, rename it there too.
  * `input.panoramaProjection = "auto"`, the new default, chooses a planar, cylindrical or spherical projection from the angles that the images cover. Set `"spherical"` for the previous default.
  * 13 new projections: `"mercator"`, `"vedutismo"` (Panini), `"fisheye"`, `"circularFisheye"`, `"orthographic"`, `"transverseCylindrical"`, `"transverseSpherical"`, `"transverseMercator"`, `"transverseVedutismo"`, `"stereographicDown"`, `"littlePlanet"`, `"cubeFace"` and `"fullSphere"`. `"all"` renders every projection.
  * Full-size panoramas are much faster. Images are aligned at a reduced size (`input.heightLimit`, `input.widthLimit`) and can be rendered from the original files with `input.renderFullSize = true`. The default, `false`, gives smaller panoramas made from the reduced images, as before.
  * `input.resizeImage` is removed. Set `input.heightLimit` and `input.widthLimit` to `Inf` to align at the original size, as `input.resizeImage = 0` did.
  * New defaults: panoramas are saved (`input.imageWrite = true`) but not shown (`input.displayPanoramas = false`). A second copy with the image numbers and outlines is saved too (`input.showPanoramaImgsNums = true`, `input.showCropBoundingBox = true`).
  * Panoramas are saved as JPEG by default (`input.imageFormat = 'jpg'`, `input.jpegQuality = 95`). `'png'` and `'tif'` are lossless. Existing PNG files are not replaced.
  * Rendering is rewritten and several times faster for every projection, blending method and flat scan. It uses all supported GPUs (`input.maxGPUs` limits the number). Panoramas that do not fit into the free GPU memory are blended in tiles, so smaller GPUs work too. Without a GPU, or when almost no GPU memory is free, the CPU is used.
  * `input.panoramaScale` sets the size of the panorama in percent. `input.maxPanoramaWidth` and `input.maxPanoramaHeight` limit it in pixels. The aspect ratio is kept, and the defaults (`100` and `Inf`) do not reduce it.
  * Flat scans use the same gain compensation as rotating cameras, which evens out the brightness better.
  * The canvas ends exactly at the outermost image pixels in every projection and for flat scans. Before, a black margin of at least 6 pixels was kept around rotating-camera panoramas. Black corners between curved image edges remain; `input.cropPanorama = true` removes them.
  * Automatic cropping no longer runs up to 2 pixels past the found rectangle.
  * Large JPEG files are saved faster, and automatic cropping is faster with the same result.
  * `input.showPanoramaImgsNums` and `input.showCropBoundingBox` work independently: the first draws the image numbers, the second the image outlines. An annotated panorama is saved if either is on. Before, both had to be on. Panoramas above 715 megapixels are not annotated, and a warning is printed.
  * `input.ApproxNumTables`, `input.ApproxBitsPerKey` and `input.ApproxProbes` are removed. They had no effect, so results do not change.
  * `input.resizeStitchedImage` and `input.useMATLABImwarp` are removed. Use `input.panoramaScale` or the pixel limits to get a smaller panorama.
  * Multiband blending can now cut seams between the images (`input.seamFinder = 'graphcut'`, the new default). Every pixel takes its detail from one image, so parallax and moving objects no longer appear twice. `input.blockGains` evens out vignetting, `input.seamBands` sets the number of bands, and `input.seamBase` sets how overall brightness is blended. `input.seamFinder = 'none'` blends as before. Objects can still be cut or repeated where the images do not line up, and rendering takes somewhat longer than with `'none'`.
  * Photos with the rare mirrored EXIF orientations 5 and 7 are loaded upright.
  * `estimateTransformationRANSAC` fits rotated images with `'similarity'` and `'rigid'`, and `estimateTransformationMLESAC` no longer stops with an error when no valid model is found. The default settings use neither, so results do not change.
  * Captions, scale bars, logos and time stamps printed at the same place on every image no longer align the images. Before, such images could be stacked on top of each other, which gave a small, distorted panorama.
  * Wrong matches between images with a narrow overlap are found and dropped. They used to pass the match test at random and could distort the alignment.
* [AutoPanoStitch release 3.2.3](https://github.com/preethamam/AutomaticPanoramicImageStitching-AutoPanoStitch-MATLAB/releases/tag/3.2.3): Added `opencv_world4120.dll`, which global feature matching needs on 64-bit Windows, to the repository (with Git LFS) and to the release assets. No code changes.
* [AutoPanoStitch release 3.2.2](https://github.com/preethamam/AutomaticPanoramicImageStitching-AutoPanoStitch-MATLAB/releases/tag/3.2.2): Changed the thumbnail image on the MATLAB File Exchange page. No code changes.
* [AutoPanoStitch release 3.2.1](https://github.com/preethamam/AutomaticPanoramicImageStitching-AutoPanoStitch-MATLAB/releases/tag/3.2.1): Documentation only, no code changes. Updated the MATLAB File Exchange title and link, corrected the list of feature detectors, and noted the MATLAB release used for testing.
* [AutoPanoStitch release 3.2.0](https://github.com/preethamam/AutomaticPanoramicImageStitching-AutoPanoStitch-MATLAB/releases/tag/3.2.0):
  * Bundle adjustment: rewritten as `bundleAdjustmentRKfFast` (rotation and focal length) and `bundleAdjustmentHFast` (planar homography). Both compute the residuals and Jacobians in vectorized form. New safeguards prevent the focal length from collapsing, which used to produce tiny or distorted panoramas.
  * Planar scenes: `input.AutoPlanar` detects a camera moving over a flat scene and switches to the planar model.
  * Image matching: `imageMatching` now also finds the individual panoramas. It keeps a weak image pair when that pair closes a loop, e.g. in a 360-degree panorama.
  * Rendering: added `input.planarView`, `input.fullPlanarPanorama` and `input.planarWideAction` for planar projections. The cut of a wrap-around panorama is placed in a gap between the images when there is one, and the canvas is never wider than 360 degrees. Planar and stereographic panoramas above 50 megapixels are scaled down instead of cropped.
  * Annotations: image outlines continue correctly across the cut of a 360-degree panorama. Line width and font size scale with the image size.
  * Straightening: vertical panoramas (camera tilting up and down) are now straightened as well.
  * Image loading: added `input.imageAutoOrientation` to turn the EXIF-based rotation on or off. Resizing now keeps the aspect ratio of every image.
  * Defaults: `input.maxIter` is now 1000 and `input.MaxMatches` is 500.
  * Fixed `matchFeaturesScratch` failing with the `'Exhaustive'` method on non-binary features such as SIFT.
  * The Optimization Toolbox is no longer required.
  * Code quality: functions validate their inputs with `arguments` blocks and have MATLAB-style help, e.g. `help matchFeaturesScratch`.
  * Upgrading: `input.forcePlanarScan` and `input.resizeImagePanoramaCluster` were removed. If you use your own `inputs.m`, add the new options listed above.
* [AutoPanoStitch release 3.0.0](https://github.com/preethamam/AutomaticPanoramicImageStitching-AutoPanoStitch-MATLAB/releases) and later releases: Bundle adjustment optimization was performed to solve for all of the camera parameters, [θ1,θ2,θ3,f], jointly.
* [AutoPanoStitch release 2.9.2](https://github.com/preethamam/AutomaticPanoramicImageStitching-AutoPanoStitch-MATLAB/releases/tag/2.9.2) and earlier releases: Bundle adjustment optimization was performed on the homography matrix.

## Citation

### Original work

1. Brown, Matthew, and David G. Lowe. "Automatic panoramic image stitching using invariant features." International journal of computer vision 74 (2007): 59-73.
2. Brown, Matthew, and David G. Lowe. "Recognising panoramas." In ICCV, vol. 3, p. 1218. 2003.

```bibtex
@article{brown2007automatic,
  title={Automatic panoramic image stitching using invariant features},
  author={Brown, Matthew and Lowe, David G},
  journal={International journal of computer vision},
  volume={74},
  pages={59--73},
  year={2007},
  publisher={Springer}
}

@inproceedings{brown2003recognising,
  title={Recognising panoramas.},
  author={Brown, Matthew and Lowe, David G and others},
  booktitle={ICCV},
  volume={3},
  pages={1218},
  year={2003}
}
```

### Cracks change detection datasets

Image stitching datasets for cracks are made available to the public. If you use the dataset related to the cracks in this compilation in your research, please use the following BibTeX entry to cite:

```bibtex
@PhdThesis{preetham2021vision,
author = {{Aghalaya Manjunatha}, Preetham},
title = {Vision-Based and Data-Driven Analytical and Experimental Studies into Condition Assessment and Change Detection of Evolving Civil, Mechanical and Aerospace Infrastructures},
school =  {University of Southern California},
year = 2021,
type = {Dissertations & Theses},
address = {3550 Trousdale Parkway Los Angeles, CA 90089},
month = {December},
note = {Condition assessment, Crack localization, Crack change detection, Synthetic crack generation, Sewer pipe condition assessment, Mechanical systems defect detection and quantification}
}
```

# Licensing

The original implementation of the automatic panaroma stitching by Dr. Matthew Brown was written in C++ and licensed under the University of British Columbia. This is being programmed and made available to public for academic and research purposes only. Please cite the relevant citations as provided in the main file.

# Acknowledgements

I express my sincere gratitude to Dr. Matthew Brown for his invaluable time in discussion and who provided clarifications on many questions. In addition, I am thankful to all the authors who made their image stitching datasets public.

# Feedback

Please rate and provide feedback for the further improvements.
