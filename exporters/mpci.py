"""Suite2p multiphoton exporter."""

from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np
import sparse

from ..core import Collection, IBLDataset
from .base import Exporter


MPCI_TIMES_DOC = """Dataset: mpci.times.npy
Units: seconds relative to session start
Type: float64
Dimensions: [nframes]
Format: npy
Description: The time of each frame. Note that there may be further offsets available for each scanline or pixel/voxel in the mpciStack.timeshift.npy dataset.
In multi-plane (z-stack) sessions a frame is one volume, timed at its first plane; add mpciStack.timeshift for the
time of each plane and line."""

MPCI_TIMESHIFT_DOC = """Dataset: mpciStack.timeshift.npy
Units: seconds relative to mpci.times
Type: float64
Dimensions: [H, W, nPlanes]
Format: npy
Description: Offset time for scanning of each voxel in the stack. Only written for multi-plane (z-stack) sessions.
The time of an ROI in each frame is mpci.times + timeshift[y, x, z], with its y, x, z from mpciROIs.stackPos."""

MPCI_BAD_FRAMES_DOC = """Dataset: mpci.badFrames.npy
Units: N/A
Type: boolean
Dimensions: [nframes]
Format: npy
Description: Bad frames as identified by processing software. Typically these are frames where the image registration was considered poor."""

MPCI_ROI_ACTIVITY_F_DOC = """Dataset: mpci.ROIActivityF.npy
Units: photodetector output units
Type: float32
Dimensions: [nFrames, nROIs]
Format: npy
Description: Mean activity of all pixels in each ROI."""

MPCI_ROI_NEUROPIL_ACTIVITY_F_DOC = """Dataset: mpci.ROINeuropilActivityF.npy
Units: photodetector output units
Type: float32
Dimensions: [nFrames, nROIs]
Format: npy
Description: Mean activity neuropil pixels neighboring each ROI."""

MPCI_ROI_ACTIVITY_DECONVOLVED_DOC = """Dataset: mpci.ROIActivityDeconvolved.npy
Units: AU
Type: float32
Dimensions: [nFrames, nROIs]
Format: npy
Description: Neuropil-subtracted deconvolved activity of each ROI using standard parameters, which can be recovered from _suite2p_ROIData.raw."""

MPCI_ROI_TYPES_DOC = """Dataset: mpciROIs.mpciROITypes.npy
Units: N/A
Type: int16
Dimensions: [nROIs]
Format: npy
Description: Numerical enumeration of ROI type for each ROI.
Values are the Suite2p manual curation label (iscell[:, 0]): 0 = nonCell,
1 = neuron."""

MPCI_CELL_CLASSIFIER_DOC = """Dataset: mpciROIs.cellClassifier.npy
Units: N/A
Type: float64
Dimensions: [nROIs]
Format: npy
Description: Floating-point cell classifier score for each ROI, ranging between 0 and 1."""

MPCI_ROI_MASKS_DOC = """Dataset: mpciROIs.masks.sparse_npz
Units: AU
Type: float
Dimensions: [nROIs, H, W]
Format: sparse_npz
Description: Floating-point mask of each ROI, in 2D or 3D according to how you did detection. Saved as a sparse array. sum(roi_mask * frames[ypix,xpix,:]) = fluorescence"""

MPCI_STACK_POS_DOC = """Dataset: mpciROIs.stackPos.npy
Units: pixels
Type: int64
Dimensions: [nROIs, 3]
Format: npy
Description: Y, X, and Z (plane) pixel coordinates of each ROI's centroid.
Y and X are pixels of the image of the ROI's FOV. Z is the index of its z-plane, from 0: always 0 in FOVs with a single
plane."""

MPCI_MEAN_IMAGE_DOC = "Description: Docstring placeholder for mpciMeanImage.images dataset"


def _fov_index(output_path: Path) -> int:
    """Read the FOV number from its ALF collection directory."""
    return int(output_path.parent.name.split("_")[-1])


def _export_frame_trace(exporter: MpciExporter, output_path: Path, source_name: str) -> Path:
    """Export a Suite2p ROI-by-frame trace as documented frame-by-ROI float32."""
    fov = exporter.fovs[_fov_index(output_path)]
    # Suite2p traces are ROI-by-frame, one file per z-plane.  The ROIs of all
    # planes are joined in plane order, the ROI order of every FOV dataset.
    traces = [
        np.load(plane["path"] / source_name, mmap_mode="r")[:, exporter.frame_start:exporter.frame_stop]
        for plane in fov["planes"]
    ]
    np.save(output_path, np.concatenate(traces).T.astype(np.float32))
    return output_path


def _load_fov_iscell(exporter: MpciExporter, output_path: Path) -> np.ndarray:
    """Return the curation rows of this FOV's ROIs, joined in z-plane order."""
    fov = exporter.fovs[_fov_index(output_path)]
    all_iscell = np.load(fov["iscell_path"])
    if fov["iscell_path"].parent.name != "combined":
        return all_iscell

    # combined/stat.npy names its key "iplane", but it holds the number of the
    # Suite2p folder (planeN) of each ROI, also in mROI runs.
    combined_stat = np.load(fov["stat_path"], allow_pickle=True)
    combined_folders = np.array([entry["iplane"] for entry in combined_stat])
    fov_iscell = []
    for plane in fov["planes"]:
        folder_index = plane["folder_index"]
        iscell = all_iscell[combined_folders == folder_index]

        # The selected combined rows must cover exactly the ROIs traced in
        # this plane's F.npy (shape [nROIs, nFrames]).
        n_plane_rois = np.load(plane["path"] / "F.npy", mmap_mode="r").shape[0]
        if iscell.shape[0] != n_plane_rois:
            raise ValueError(
                f"combined/stat.npy has {iscell.shape[0]} rows for plane {folder_index}, but "
                f"{plane['path'] / 'F.npy'} has {n_plane_rois} ROIs"
            )

        # A plane-level iscell.npy holds the same classifier probabilities in
        # plane ROI order, so a mismatch means the combined rows are misordered.
        plane_iscell_path = plane["path"] / "iscell.npy"
        if plane_iscell_path.is_file():
            plane_iscell = np.load(plane_iscell_path)
            if plane_iscell.shape[0] != iscell.shape[0] or not np.allclose(
                plane_iscell[:, 1], iscell[:, 1], rtol=0, atol=1e-12
            ):
                raise ValueError(
                    f"Classifier probabilities in {plane_iscell_path} do not match the "
                    f"combined/iscell.npy rows selected for plane {folder_index}; the combined "
                    "row order does not match the plane ROI order"
                )
        fov_iscell.append(iscell)
    return np.concatenate(fov_iscell)


def export_mpci_times(exporter: MpciExporter, output_path: Path) -> Path:
    """Write one session-relative frame timestamp per FOV frame."""
    fov_index = _fov_index(output_path)
    np.save(output_path, exporter.times_by_fov[fov_index])
    return output_path


def export_mpci_timeshift(exporter: MpciExporter, output_path: Path) -> Path:
    """Write the scan delay of each voxel relative to the FOV's frame times."""
    fov = exporter.fovs[_fov_index(output_path)]
    line_shifts = exporter.line_shifts_by_fov[_fov_index(output_path)]
    # Lines (Y) and planes (Z) add up.  The delay along a line is negligible,
    # so every X of a line has the same value.
    timeshift = line_shifts[:, np.newaxis, np.newaxis] + exporter.plane_delays
    np.save(output_path, np.repeat(timeshift, fov["width"], axis=1))
    return output_path


def export_mpci_roi_activity_f(exporter: MpciExporter, output_path: Path) -> Path:
    """Write Suite2p F as frame-by-ROI fluorescence."""
    return _export_frame_trace(exporter, output_path, "F.npy")


def export_mpci_bad_frames(exporter: MpciExporter, output_path: Path) -> Path:
    """Combine Suite2p registration flags with timing-derived bad frames."""
    fov = exporter.fovs[_fov_index(output_path)]
    # A volume is bad if any of its planes is bad.
    bad_frames = exporter.timing_bad_frames.copy()
    for plane in fov["planes"]:
        ops = np.load(plane["path"] / "ops.npy", allow_pickle=True).item()
        plane_bad_frames = np.asarray(ops.get("badframes", np.zeros(int(ops["nframes"]))), dtype=bool)
        bad_frames |= plane_bad_frames[exporter.frame_start:exporter.frame_stop]
    np.save(output_path, bad_frames)
    return output_path


def export_mpci_roi_neuropil_activity_f(exporter: MpciExporter, output_path: Path) -> Path:
    """Write Suite2p Fneu as frame-by-ROI neuropil fluorescence."""
    return _export_frame_trace(exporter, output_path, "Fneu.npy")


def export_mpci_roi_activity_deconvolved(exporter: MpciExporter, output_path: Path) -> Path:
    """Write Suite2p spks as frame-by-ROI deconvolved activity."""
    return _export_frame_trace(exporter, output_path, "spks.npy")


def export_mpci_roi_types(exporter: MpciExporter, output_path: Path) -> Path:
    """Write the Suite2p manual curation label (0 = nonCell, 1 = neuron) for each ROI."""
    np.save(output_path, _load_fov_iscell(exporter, output_path)[:, 0].astype(np.int16))
    return output_path


def export_mpci_cell_classifier(exporter: MpciExporter, output_path: Path) -> Path:
    """Write the Suite2p cell-classification probability for each ROI."""
    np.save(output_path, _load_fov_iscell(exporter, output_path)[:, 1].astype(np.float64))
    return output_path


def export_mpci_roi_masks(exporter: MpciExporter, output_path: Path) -> Path:
    """Write sparse weighted ROI masks from Suite2p stat pixel coordinates."""
    fov = exporter.fovs[_fov_index(output_path)]
    # Masks are 2D also in multi-plane FOVs, because Suite2p detects ROIs in
    # each plane separately; mpciROIs.stackPos gives the plane of each ROI.
    rois = [
        roi
        for plane in fov["planes"]
        for roi in np.load(plane["path"] / "stat.npy", allow_pickle=True)
    ]
    coordinates = []
    weights = []
    for roi_index, roi in enumerate(rois):
        ypix = np.asarray(roi["ypix"], dtype=np.int64)
        xpix = np.asarray(roi["xpix"], dtype=np.int64)
        coordinates.append(np.vstack((np.full(ypix.size, roi_index), ypix, xpix)))
        weights.append(np.asarray(roi["lam"], dtype=np.float32))
    coords = np.concatenate(coordinates, axis=1) if coordinates else np.empty((3, 0), dtype=np.int64)
    data = np.concatenate(weights) if weights else np.empty(0, dtype=np.float32)
    masks = sparse.COO(coords, data, shape=(len(rois), fov["height"], fov["width"]))
    # sparse.save_npz appends .npz to path strings, so pass a stream to keep
    # the ALF extension supplied by the dataset definition.
    with output_path.open("wb") as stream:
        sparse.save_npz(stream, masks)
    return output_path


def export_mpci_stack_pos(exporter: MpciExporter, output_path: Path) -> Path:
    """Write each ROI centroid as Y, X, and plane pixel coordinates."""
    fov = exporter.fovs[_fov_index(output_path)]
    positions = []
    for z, plane in enumerate(fov["planes"]):
        for roi in np.load(plane["path"] / "stat.npy", allow_pickle=True):
            y, x = np.asarray(roi["med"])[:2]
            positions.append((round(float(y)), round(float(x)), z))
    np.save(output_path, np.array(positions, dtype=np.int64).reshape(-1, 3))
    return output_path


def export_mpci_mean_image(exporter: MpciExporter, output_path: Path) -> Path:
    """Write the calcium-channel mean image with plane and channel axes."""
    fov = exporter.fovs[_fov_index(output_path)]
    images = [
        np.load(plane["path"] / "ops.npy", allow_pickle=True).item()["meanImg"]
        for plane in fov["planes"]
    ]
    np.save(output_path, np.stack(images, axis=2).astype(np.float64)[:, :, :, np.newaxis])
    return output_path


class MpciExporter(Exporter):
    settings = {
        # batch_list is populated lazily by get_collections().  Users may
        # replace it with relative Suite2p run paths before exporting.
        "batch_list": [],
        # The first discovered batch is selected by default.  A user-provided
        # relative Path is preserved by later get_collections() calls.
        "selected_batch": None,
        # When True, each FOV is timed at the midpoint of its share of the DI3
        # onset-to-offset window instead of at the start of that share.
        "mid_frame_times": False,
    }
    datasets = {
        "mpci.times.npy": IBLDataset(
            ibl_object="mpci",
            attribute="times",
            extension="npy",
            namespace=None,
            export_fn=export_mpci_times,
            docstring=MPCI_TIMES_DOC,
        ),
        "mpciStack.timeshift.npy": IBLDataset(
            ibl_object="mpciStack",
            attribute="timeshift",
            extension="npy",
            namespace=None,
            export_fn=export_mpci_timeshift,
            docstring=MPCI_TIMESHIFT_DOC,
        ),
        "mpci.badFrames.npy": IBLDataset(
            ibl_object="mpci",
            attribute="badFrames",
            extension="npy",
            namespace=None,
            export_fn=export_mpci_bad_frames,
            docstring=MPCI_BAD_FRAMES_DOC,
        ),
        "mpci.ROIActivityF.npy": IBLDataset(
            ibl_object="mpci",
            attribute="ROI_activity_F",
            extension="npy",
            namespace=None,
            export_fn=export_mpci_roi_activity_f,
            docstring=MPCI_ROI_ACTIVITY_F_DOC,
        ),
        "mpci.ROINeuropilActivityF.npy": IBLDataset(
            ibl_object="mpci",
            attribute="ROI_neuropil_activity_F",
            extension="npy",
            namespace=None,
            export_fn=export_mpci_roi_neuropil_activity_f,
            docstring=MPCI_ROI_NEUROPIL_ACTIVITY_F_DOC,
        ),
        "mpci.ROIActivityDeconvolved.npy": IBLDataset(
            ibl_object="mpci",
            attribute="ROI_activity_deconvolved",
            extension="npy",
            namespace=None,
            export_fn=export_mpci_roi_activity_deconvolved,
            docstring=MPCI_ROI_ACTIVITY_DECONVOLVED_DOC,
        ),
        "mpciROIs.mpciROITypes.npy": IBLDataset(
            ibl_object="mpciROIs",
            attribute="mpciROITypes",
            extension="npy",
            namespace=None,
            export_fn=export_mpci_roi_types,
            docstring=MPCI_ROI_TYPES_DOC,
        ),
        "mpciROIs.cellClassifier.npy": IBLDataset(
            ibl_object="mpciROIs",
            attribute="cellClassifier",
            extension="npy",
            namespace=None,
            export_fn=export_mpci_cell_classifier,
            docstring=MPCI_CELL_CLASSIFIER_DOC,
        ),
        "mpciROIs.masks.sparse_npz": IBLDataset(
            ibl_object="mpciROIs",
            attribute="masks",
            extension="sparse_npz",
            namespace=None,
            export_fn=export_mpci_roi_masks,
            docstring=MPCI_ROI_MASKS_DOC,
        ),
        "mpciROIs.stackPos.npy": IBLDataset(
            ibl_object="mpciROIs",
            attribute="stackPos",
            extension="npy",
            namespace=None,
            export_fn=export_mpci_stack_pos,
            docstring=MPCI_STACK_POS_DOC,
        ),
        "mpciMeanImage.images.npy": IBLDataset(
            ibl_object="mpciMeanImage",
            attribute="images",
            extension="npy",
            namespace=None,
            export_fn=export_mpci_mean_image,
            docstring=MPCI_MEAN_IMAGE_DOC,
        ),
    }

    def _handle_batching(self) -> bool:
        """Select a Suite2p run and store this session's position within it."""
        session_converter = self.session_converter
        current_session_key = (
            session_converter.modality.casefold(),
            session_converter.subject.casefold(),
            session_converter.date.replace("-", ""),
            session_converter.session_number,
        )

        if not self.batch_list:
            processed_subject_path = (
                session_converter.processed_data_root
                / session_converter.modality
                / session_converter.subject
            )
            if processed_subject_path.is_dir():
                for db_path in processed_subject_path.rglob("db.npy"):
                    run_path = db_path.parent
                    has_plane_folder = any(
                        path.is_dir()
                        and re.fullmatch(r"plane\d+", path.name, re.IGNORECASE)
                        for path in run_path.iterdir()
                    )
                    if not has_plane_folder:
                        continue

                    data_paths = np.load(db_path, allow_pickle=True).item()["data_path"]
                    if isinstance(data_paths, (str, Path)):
                        data_paths = [data_paths]

                    session_keys = []
                    for data_path in data_paths:
                        parts = [
                            part
                            for part in str(data_path).replace("\\", "/").split("/")
                            if part
                        ]
                        two_p_index = max(
                            i for i, part in enumerate(parts) if part.casefold() == "2p"
                        )
                        modality, subject, date, session_number = parts[
                            two_p_index : two_p_index + 4
                        ]
                        session_keys.append(
                            (
                                modality.casefold(),
                                subject.casefold(),
                                date.replace("-", ""),
                                int(session_number),
                            )
                        )

                    if session_keys.count(current_session_key) == 1:
                        self.batch_list.append(
                            run_path.relative_to(processed_subject_path)
                        )

        if self.selected_batch is None and self.batch_list:
            self.selected_batch = self.batch_list[0]
        if not self.batch_list:
            return False

        processed_subject_path = (
            session_converter.processed_data_root
            / session_converter.modality
            / session_converter.subject
        )
        run_path = processed_subject_path / self.selected_batch

        db_path = run_path / "db.npy"
        data_paths = np.load(db_path, allow_pickle=True).item()["data_path"]
        if isinstance(data_paths, (str, Path)):
            data_paths = [data_paths]

        session_keys = []
        # Suite2p concatenates trace frames in db.npy data_path order, so the
        # same order defines the frame offsets for the selected session.
        for data_path in data_paths:
            parts = [part for part in str(data_path).replace("\\", "/").split("/") if part]
            two_p_index = max(i for i, part in enumerate(parts) if part.casefold() == "2p")
            modality, subject, date, session_number = parts[
                two_p_index : two_p_index + 4
            ]
            session_keys.append(
                (
                    modality.casefold(),
                    subject.casefold(),
                    date.replace("-", ""),
                    int(session_number),
                )
            )
        if session_keys.count(current_session_key) != 1:
            raise ValueError(
                f"Current session {current_session_key} must occur exactly once in db data_path: "
                f"{session_keys}"
            )

        self.run_path = run_path
        self.data_paths = data_paths
        self.session_index = session_keys.index(current_session_key)
        return True

    def _session_frame_range(self, plane_path: Path, ops: dict) -> tuple[int, int]:
        """Return this session's first and last + 1 frame in one Suite2p folder."""
        # Suite2p stores the frames read from each tiff in frames_per_file,
        # aligned with file_list.  A session's frame count is the sum over the
        # tiffs inside its data_path folder.
        session_frame_counts = []
        for data_path in self.data_paths:
            frame_count = 0
            for file_path, file_frame_count in zip(ops["file_list"], ops["frames_per_file"]):
                if Path(file_path).parent == Path(data_path):
                    frame_count += int(file_frame_count)
            session_frame_counts.append(frame_count)

        # Frames from a tiff outside every data_path folder would shift the
        # offsets of later sessions.
        if sum(session_frame_counts) != int(ops["nframes"]):
            raise ValueError(
                f"Suite2p frame counts {session_frame_counts} of {self.data_paths} add up to "
                f"{sum(session_frame_counts)}, but {plane_path} has {int(ops['nframes'])} frames"
            )

        frame_start = sum(session_frame_counts[: self.session_index])
        return frame_start, frame_start + session_frame_counts[self.session_index]

    def _handle_planes(self) -> dict[int, dict]:
        """Return lightweight metadata for each FOV in the selected run.

        An FOV is one ROI of the microscope (Suite2p's ``iroi``) and holds all
        its z-planes, in ``iplane`` order.  The frame range of this session,
        which is the same in every plane, is stored in ``frame_start`` and
        ``frame_stop``.
        """
        planes = []
        for path in self.run_path.iterdir():
            match = re.fullmatch(r"plane(\d+)", path.name, re.IGNORECASE)
            if path.is_dir() and match:
                planes.append((int(match.group(1)), path))
        planes.sort()
        if not planes:
            raise FileNotFoundError(f"No planeX folders found in {self.run_path}")

        # Suite2p writes one planeN folder per ROI and z-plane.  Its ops.npy
        # tells which: iroi (absent when the run has no mROIs) and iplane.
        fovs = {}
        frame_ranges = {}
        required_plane_files = ("F.npy", "Fneu.npy", "spks.npy", "stat.npy", "ops.npy")
        for folder_index, plane_path in planes:
            missing = [
                filename
                for filename in required_plane_files
                if not (plane_path / filename).is_file()
            ]
            if missing:
                raise FileNotFoundError(f"Missing files in {plane_path}: {missing}")
            ops = np.load(plane_path / "ops.npy", allow_pickle=True).item()
            frame_ranges[plane_path.name] = self._session_frame_range(plane_path, ops)
            fov = fovs.setdefault(
                int(ops.get("iroi", 0)),
                {
                    "height": int(ops["Ly"]),
                    "width": int(ops["Lx"]),
                    "n_planes": int(ops["nplanes"]),
                    "planes": [],
                },
            )
            fov["planes"].append(
                {
                    "folder_index": folder_index,
                    "path": plane_path,
                    "iplane": int(ops["iplane"]),
                }
            )

        # The position of a plane in its FOV is its Z, so none may be missing.
        for fov_index, fov in fovs.items():
            fov["planes"].sort(key=lambda plane: plane["iplane"])
            found_planes = [plane["iplane"] for plane in fov["planes"]]
            if found_planes != list(range(fov["n_planes"])):
                raise ValueError(
                    f"FOV_{fov_index:02d} must have z-planes 0 to {fov['n_planes'] - 1}, but "
                    f"{self.run_path} has {found_planes}"
                )

        # Planes with different frames mean an incomplete volume.
        if len(set(frame_ranges.values())) != 1:
            raise ValueError(
                "The Suite2p planes have different frames for this session (first, last + 1): "
                f"{frame_ranges}"
            )
        self.frame_start, self.frame_stop = next(iter(frame_ranges.values()))

        combined_path = self.run_path / "combined"
        if combined_path.is_dir():
            for filename in ("iscell.npy", "stat.npy"):
                if not (combined_path / filename).is_file():
                    raise FileNotFoundError(
                        f"Missing combined curation file: {combined_path / filename}"
                    )
            for fov in fovs.values():
                fov["iscell_path"] = combined_path / "iscell.npy"
                fov["stat_path"] = combined_path / "stat.npy"
        elif len(planes) == 1:
            fov = next(iter(fovs.values()))
            plane_path = fov["planes"][0]["path"]
            iscell_path = plane_path / "iscell.npy"
            if not iscell_path.is_file():
                raise FileNotFoundError(f"Missing single-plane curation file: {iscell_path}")
            fov["iscell_path"] = iscell_path
            fov["stat_path"] = plane_path / "stat.npy"
        else:
            raise FileNotFoundError(
                "Multi-plane runs require combined/iscell.npy and combined/stat.npy"
            )

        return fovs

    def _prepare_fov_timing(self) -> int:
        """Store the frame times, scan delays and timing-derived bad frames.

        The microscope gives one DI3 tick per z-plane, so with N planes a frame
        (volume) is N ticks.  Each FOV is timed in the first plane of the
        volume, at the start of its share of the DI3 window, or at the midpoint
        of that share when the ``mid_frame_times`` setting is on.  Returns the
        number of frames.
        """
        fovs = self.fovs
        timing_path = self.session_converter.raw_file("microscopetimes.csv")
        with timing_path.open(newline="") as stream:
            rows = list(csv.reader(stream))

        use_third_column = not any(
            len(row) > 1 and row[1].strip() == "DI3" for row in rows
        )
        di3_times = []
        paired_di3_times = []
        none_times = []
        pending = None
        for row in rows:
            label = (
                row[2].strip()
                if use_third_column and len(row) > 2
                else "" if use_third_column else row[1].strip()
            )
            if label == "DI3":
                pending = float(row[0])
                di3_times.append(pending)
            elif label in {"", "None"} and pending is not None:
                paired_di3_times.append(pending)
                none_times.append(float(row[0]))
                pending = None

        di3_times = np.asarray(di3_times, dtype=np.float64)
        paired_di3_times = np.asarray(paired_di3_times, dtype=np.float64)
        cycle_widths = np.asarray(none_times, dtype=np.float64) - paired_di3_times
        timing_bad = np.zeros(di3_times.size, dtype=bool)

        # Preserve the common final-frame edge case where the last None edge is absent.
        if paired_di3_times.size == di3_times.size - 1:
            cycle_widths = np.append(cycle_widths, np.median(cycle_widths[-100:]))
            timing_bad[-1] = True

        # One row per volume, one column per z-plane.  Without z-planes this is
        # a single column holding every tick.
        n_planes = next(iter(fovs.values()))["n_planes"]
        if di3_times.size % n_planes:
            raise ValueError(
                f"Incomplete volume: {timing_path} has {di3_times.size} DI3 frames, which is not "
                f"a multiple of the {n_planes} z-planes"
            )
        volume_ticks = di3_times.reshape(-1, n_planes)
        first_plane_widths = cycle_widths.reshape(-1, n_planes)[:, 0]
        self.timing_bad_frames = timing_bad.reshape(-1, n_planes).any(axis=1)

        # Delay of each z-plane after the first plane of its volume.
        self.plane_delays = np.median(volume_ticks - volume_ticks[:, :1], axis=0)

        # The FOVs (ROIs) are strips of lines scanned one after the other
        # within each plane, in FOV order.
        total_height = sum(fov["height"] for fov in fovs.values())
        line_duration = np.median(cycle_widths) / total_height
        height_before = 0
        self.times_by_fov = {}
        self.line_shifts_by_fov = {}
        for fov_index in sorted(fovs):
            height = fovs[fov_index]["height"]
            # The FOV's first line, or its middle line with mid_frame_times;
            # for a single FOV the latter is the DI3 onset/offset halfpoint.
            timed_line = height / 2 if self.mid_frame_times else 0
            corrected = volume_ticks[:, 0] + first_plane_widths * (height_before + timed_line) / total_height
            self.times_by_fov[fov_index] = (
                corrected - self.session_converter.session_time_zero
            )
            # Delay of each line of the FOV relative to the line timed above.
            self.line_shifts_by_fov[fov_index] = (np.arange(height) - timed_line) * line_duration
            height_before += height

        return volume_ticks.shape[0]

    def conversion_metadata(self) -> dict[str, object]:
        """Settings, plus the Suite2p run read, this session's frames in it and the plane folders of each FOV."""
        return {
            **super().conversion_metadata(),
            "runPath": self.run_path,
            "sessionFrames": [self.frame_start, self.frame_stop],
            "fovs": {
                f"FOV_{index:02d}": [plane["path"] for plane in fov["planes"]]
                for index, fov in sorted(self.fovs.items())
            },
        }

    def get_collections(self) -> list[Collection]:
        if not self._handle_batching():
            return []

        self.fovs = self._handle_planes()

        # Prepare FOV timestamps from only the requested raw session.
        # They correspond directly to the trace segment selected below.
        session_frame_count = self._prepare_fov_timing()
        expected_frame_count = self.frame_stop - self.frame_start
        if session_frame_count != expected_frame_count:
            raise ValueError(
                f"Current session timing contains {session_frame_count} frames (volumes if there "
                f"are z-planes), but the selected Suite2p run has {expected_frame_count} frames for it"
            )

        alf = Collection("alf")
        for fov_index, fov in sorted(self.fovs.items()):
            # Scan delays are only written for FOVs with several z-planes.
            stack_datasets = [self.datasets["mpciStack.timeshift.npy"]] if fov["n_planes"] > 1 else []
            alf.collections.append(
                Collection(
                    "FOV",
                    index=fov_index,
                    datasets=[
                        self.datasets["mpci.times.npy"],
                        self.datasets["mpci.badFrames.npy"],
                        self.datasets["mpci.ROIActivityF.npy"],
                        self.datasets["mpci.ROINeuropilActivityF.npy"],
                        self.datasets["mpci.ROIActivityDeconvolved.npy"],
                        self.datasets["mpciROIs.mpciROITypes.npy"],
                        self.datasets["mpciROIs.cellClassifier.npy"],
                        self.datasets["mpciROIs.masks.sparse_npz"],
                        self.datasets["mpciROIs.stackPos.npy"],
                        self.datasets["mpciMeanImage.images.npy"],
                        *stack_datasets,
                    ],
                )
            )
        return [alf]
