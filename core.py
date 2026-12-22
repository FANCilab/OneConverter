from __future__ import annotations

import json
import os
import shutil
import subprocess
from datetime import date as Date, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from dataclasses import dataclass, field
from typing import Callable, Iterator

from one.alf import spec
from one.alf.cache import make_parquet_db
from one.alf.path import PureALFPath

# Dataset descriptions live in this file at the top of the ONE root, next to
# ONE's sessions.pqt and datasets.pqt.  ONE ignores it: it is outside every
# session folder and is not a .pqt table.
DATASET_TYPES_FILENAME = "dataset_types.json"

# Raw files are named "<subject>_<YYYYMMDD>_<session>_<suffix>".  Older raw
# sessions use the unprefixed legacy name listed here for each suffix instead.
LEGACY_RAW_FILENAMES = {
    "microscopetimes.csv": "timestamped_digital.csv",
    "encoder.csv": "encoder_log.csv",
    "sparsenoise.bin": "SparseNoise_Log.bin",
    "vidtimes.csv": "times_grid.csv",
}


@dataclass
class IBLDataset:
    ibl_object: str
    attribute: str
    extension: str
    export_fn: Callable[[object, Path], Path]
    namespace: str | None = None
    timescale: str | None = None
    docstring: str | None = None
    extra: tuple[str, ...] = ()
    _path: PureALFPath = field(init=False, repr=False)

    def __post_init__(self) -> None:
        filename = spec.to_alf(
            self.ibl_object, self.attribute, self.extension,
            namespace=self.namespace, timescale=self.timescale, extra=self.extra,
        )
        self._path = PureALFPath(filename)
        if not self._path.is_dataset():
            raise ValueError(f"Invalid ALF dataset filename: {filename}")

    @property
    def filename(self) -> str:
        return self._path.name

    def export(self, exporter: object, output_path: Path) -> Path:
        """Export this dataset with its owning exporter to ``output_path``."""
        return self.export_fn(exporter, output_path)


@dataclass
class Collection:
    name: str
    index: int | None = None
    datasets: list[IBLDataset] = field(default_factory=list)
    collections: list[Collection] = field(default_factory=list)

    @property
    def dirname(self) -> str:
        return self.name if self.index is None else f"{self.name}_{self.index:02d}"

    def walk(self, parent: Path = Path()) -> Iterator[tuple[Path, IBLDataset]]:
        """Yield relative output paths and their datasets without opening files."""
        path = parent / self.dirname
        for dataset in sorted(self.datasets, key=lambda item: item.filename):
            yield path / dataset.filename, dataset
        for collection in sorted(self.collections, key=lambda item: item.dirname):
            yield from collection.walk(path)

    def list(self) -> list[str]:
        return [path.as_posix() for path, _ in self.walk()]


class Exporters(list[object]):
    """Session exporters, addressable by position or exporter class name."""

    def __getattr__(self, exporter_name: str) -> object:
        """Return the exporter whose class name is ``exporter_name``."""
        for exporter in self:
            if type(exporter).__name__ == exporter_name:
                return exporter
        raise AttributeError(
            f"No {exporter_name!r} exporter is available for this session"
        )


class OneSessionConverter:
    """Convert one experimental session into an IBL-compatible local session."""

    def __init__(
        self,
        modality: str,
        subject: str,
        date: str,
        session_number: int,
        *,
        raw_data_root: str | Path,
        processed_data_root: str | Path,
        one_root: str | Path,
    ):
        for label, value in (("modality", modality), ("subject", subject)):
            if not value or value in (".", "..") or any(c in value for c in "/\\:"):
                raise ValueError(f"{label} must be one directory name: {value!r}")

        try:
            if len(date) == 8 and date.isdigit():
                date = Date.fromisoformat(f"{date[:4]}-{date[4:6]}-{date[6:8]}").isoformat()
            elif Date.fromisoformat(date).isoformat() != date:
                raise ValueError
        except ValueError:
            raise ValueError(f"date must use YYYY-MM-DD or YYYYMMDD: {date!r}")

        if isinstance(session_number, bool) or not isinstance(session_number, int) or session_number < 1:
            raise ValueError(f"session_number must be a positive integer: {session_number!r}")

        self.modality = modality
        self.subject = subject
        self.date = date
        self.session_number = session_number

        self.raw_data_root = Path(raw_data_root)
        self.processed_data_root = Path(processed_data_root)
        # ONE's cache root: converted sessions are written directly below it as
        # subject/date/number, and ONE indexes them from here.  The modality
        # only appears in the raw and processed source paths.
        self.one_root = Path(one_root)

        self.relative_path = Path(subject) / date / f"{session_number:03d}"
        source_relative_path = Path(modality) / subject / date.replace("-", "") / str(session_number)
        self.raw_path = self.raw_data_root / source_relative_path
        self.session_time_zero = float(self.raw_file("microscopetimes.csv").open().readline().split(",", 1)[0])

        # This is the session output root, containing alf/ and raw_passive_data/.
        self.session_path = self.one_root / self.relative_path

        self.exporters = self.get_exporters()

    def raw_file(self, suffix: str) -> Path:
        """Return the raw file named "<subject>_<YYYYMMDD>_<session>_<suffix>".

        Older raw sessions do not have the prefixed file; for them the
        legacy name of ``suffix`` in ``LEGACY_RAW_FILENAMES`` is returned.
        """
        path = self.raw_path / f"{self.subject}_{self.date.replace('-', '')}_{self.session_number}_{suffix}"
        if path.is_file():
            return path
        return self.raw_path / LEGACY_RAW_FILENAMES[suffix]

    def get_exporters(self) -> Exporters:
        """Return the stable exporter instances available for this session."""
        if hasattr(self, "exporters"):
            return self.exporters

        # Import lazily to avoid a circular import: exporters use the Collection
        # and IBLDataset types defined above in this module.
        from .exporters import REGISTERED_EXPORTERS

        # Instantiate each registered exporter, then retain only exporters
        # whose get_collections() finds a valid acquisition for this session.
        # The retained instances remain stable so users can adjust settings.
        exporters = Exporters()
        for exporter_class in REGISTERED_EXPORTERS:
            exporter = exporter_class(self)
            if exporter.get_collections():
                print(repr(exporter))
                exporters.append(exporter)
        return exporters

    def export(self, force_export: bool = False) -> list[Path]:
        """Export this session's registered datasets and return their paths.

        Export functions receive their owning exporter so they can use its
        session and any user-adjusted exporter settings.
        ``Collection.walk`` supplies paths relative to the session output
        root, including the collection directory and ALF filename.

        If the session output directory already contains files, nothing is
        written and an empty list is returned.  Pass ``force_export=True`` to
        export again and overwrite the existing datasets.

        The export is all or nothing: every dataset is first written to a
        staging folder, ``one_root/.converting/<subject>_<date>_<number>``,
        which ONE does not index.  Only when all of them are written do they
        move to the session output directory: a new session is renamed into
        place in one step; with ``force_export`` each new file replaces its old
        version, and files that are not exported (such as analysis results)
        are kept.  If an export function raises, nothing is moved and the
        session output directory is left as it was.  The staging folder is
        deleted at the end, and at the start of the next export of the session
        if a killed process left it behind.

        With the datasets, the export writes ``alf/_fanci_conversion.meta.json``,
        the record of the conversion (``conversion_metadata``): exporter
        settings, source folders, the files written and the converter version.

        Every call ends by rebuilding the ONE cache tables (``sessions.pqt``
        and ``datasets.pqt``) in ``one_root`` with
        ``one.alf.cache.make_parquet_db``, so ``ONE(cache_dir=one_root)``
        always indexes the current contents.  This happens even when the
        session was already exported.

        Every call also writes the documentation of all converter dataset
        types into ``one_root/dataset_types.json`` (see
        ``update_dataset_types``), where ``explain_dataset`` reads it.
        """
        exported_paths: list[Path] = []

        # A session counts as already exported when any file exists below its
        # output root; individual datasets are not checked.  Exports are all or
        # nothing (below), so such a session was exported completely.
        already_exported = self.session_path.is_dir() and any(
            path.is_file() for path in self.session_path.rglob("*")
        )
        if already_exported and not force_export:
            print(
                f"{self.session_path} is already exported; "
                "use export(force_export=True) to export again."
            )
        else:
            exporter_collections = [
                (exporter, exporter.get_collections()) for exporter in self.exporters
            ]
            self.collections = [
                collection
                for exporter, collections in exporter_collections
                for collection in collections
            ]

            # The staging folder has no subject/date/number structure, so ONE
            # never indexes it, and it is on the same drive as the session
            # output directory, so moving files from it is a rename.
            staging_path = (
                self.one_root / ".converting"
                / f"{self.subject}_{self.date}_{self.session_number:03d}"
            )
            # Left behind by an export whose process was killed.
            shutil.rmtree(staging_path, ignore_errors=True)
            try:
                relative_output_paths = []
                self.exported_datasets = {}
                for exporter, collections in exporter_collections:
                    written = self.exported_datasets[type(exporter).__name__] = []
                    for collection in collections:
                        for relative_output_path, dataset in collection.walk():
                            output_path = staging_path / relative_output_path
                            output_path.parent.mkdir(parents=True, exist_ok=True)
                            dataset.export(exporter, output_path)
                            relative_output_paths.append(relative_output_path)
                            written.append(relative_output_path)

                # The record of the conversion, written last so it lists every
                # dataset; it is moved into place with them.
                relative_output_path = Path("alf") / CONVERSION_METADATA.filename
                output_path = staging_path / relative_output_path
                output_path.parent.mkdir(parents=True, exist_ok=True)
                CONVERSION_METADATA.export(self, output_path)
                relative_output_paths.append(relative_output_path)

                # Every dataset is written: move them to the session output
                # directory.  A new session (or one holding only empty folders)
                # is renamed into place in one step; an exported session keeps
                # its other files and gets each new file in place of its old one.
                if already_exported:
                    for relative_output_path in relative_output_paths:
                        output_path = self.session_path / relative_output_path
                        output_path.parent.mkdir(parents=True, exist_ok=True)
                        os.replace(staging_path / relative_output_path, output_path)
                else:
                    shutil.rmtree(self.session_path, ignore_errors=True)
                    self.session_path.parent.mkdir(parents=True, exist_ok=True)
                    staging_path.rename(self.session_path)
                exported_paths = [
                    self.session_path / relative_output_path
                    for relative_output_path in relative_output_paths
                ]
            finally:
                shutil.rmtree(staging_path, ignore_errors=True)
                # Remove .converting once no export is staged in it.
                try:
                    staging_path.parent.rmdir()
                except OSError:
                    pass

        # Re-index the whole ONE root on every call, including when the
        # session was already exported, so the parquet cache is never stale.
        make_parquet_db(self.one_root)

        # Import lazily to avoid a circular import, as in get_exporters().
        from .exporters import REGISTERED_EXPORTERS

        # Publish the documentation of every dataset type the converter knows,
        # not only this session's, so docstring edits reach the JSON file on
        # the next export() call of any session.
        update_dataset_types(self.one_root, {
            **{
                dataset.filename: dataset.docstring
                for exporter_class in REGISTERED_EXPORTERS
                for dataset in exporter_class.datasets.values()
            },
            CONVERSION_METADATA.filename: CONVERSION_METADATA.docstring,
        })

        return exported_paths

    def conversion_metadata(self) -> dict:
        """Return the record of this conversion saved in ``_fanci_conversion.meta.json``.

        ``self.exported_datasets``, set by ``export``, maps each exporter's
        class name to the paths, relative to the session output root, of the
        datasets it wrote.
        """
        package_path = Path(__file__).resolve().parent
        try:
            package_version = version("OneConverter")
        except PackageNotFoundError:
            package_version = None

        def git(*arguments: str) -> str | None:
            try:
                result = subprocess.run(
                    ["git", "-C", str(package_path), *arguments],
                    capture_output=True, text=True, timeout=10,
                )
            except (OSError, subprocess.TimeoutExpired):
                return None
            return result.stdout.strip() if result.returncode == 0 else None

        commit = git("rev-parse", "HEAD")
        status = git("status", "--porcelain") if commit else None
        return {
            "created": datetime.now().isoformat(timespec="seconds"),
            "converter": {
                "version": package_version,
                "commit": commit,
                "uncommittedChanges": None if status is None else bool(status),
            },
            "session": {
                "modality": self.modality,
                "subject": self.subject,
                "date": self.date,
                "number": self.session_number,
                "rawPath": self.raw_path,
                "processedDataRoot": self.processed_data_root,
            },
            "exporters": {
                type(exporter).__name__: {
                    **exporter.conversion_metadata(),
                    "datasets": self.exported_datasets[type(exporter).__name__],
                }
                for exporter in self.exporters
            },
        }


def _json_value(value: object) -> object:
    """JSON form of the values json cannot write: paths as forward-slash text."""
    if isinstance(value, Path):
        return value.as_posix()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def export_conversion_metadata(converter: OneSessionConverter, output_path: Path) -> Path:
    """Write the record of the conversion (``OneSessionConverter.conversion_metadata``) as JSON."""
    output_path.write_text(
        json.dumps(converter.conversion_metadata(), indent=1, default=_json_value), encoding="utf-8"
    )
    return output_path


CONVERSION_METADATA_DOC = """Dataset: _fanci_conversion.meta.json
Units: N/A
Type: dict
Dimensions: N/A
Format: json
Description: How the session was converted, written by OneConverter with the datasets of the conversion.
Keys: created (date and time of the conversion); converter (OneConverter version, git commit, and whether its checkout
had uncommitted changes); session (modality, subject, date, number, raw session folder and processed data root read);
exporters (for each exporter used: settings, the values its export used; datasets, the files it wrote, relative to the
session folder; MpciExporter also: runPath, the Suite2p run read; sessionFrames, first and last + 1 frame of this
session in that run; fovs, the Suite2p plane folders of each FOV, one per z-plane in Z order)."""

CONVERSION_METADATA = IBLDataset(
    ibl_object="conversion",
    attribute="meta",
    extension="json",
    namespace="fanci",
    export_fn=export_conversion_metadata,  # called by OneSessionConverter.export, with the converter
    docstring=CONVERSION_METADATA_DOC,
)


def update_dataset_types(one_root: str | Path, descriptions: dict[str, str | None]) -> Path:
    """Add or replace dataset descriptions in ``one_root/dataset_types.json``.

    ``descriptions`` maps ALF dataset filenames (namespace, object, attribute
    and extension, without the collection), such as
    ``"_ibl_wheel.position.npy"``, to their documentation.  Entries already in
    the file are kept; entries with the same filename are replaced, like
    ``dict.update``.  Both ``OneSessionConverter.export`` and scripts that
    write their own datasets below ``one_root`` use this function, so
    ``explain_dataset`` can document any of them.

    Returns the path of the JSON file.
    """
    dataset_types_path = Path(one_root) / DATASET_TYPES_FILENAME

    # Start from the existing entries so descriptions written by other
    # scripts survive this update.
    dataset_types = {}
    if dataset_types_path.is_file():
        dataset_types = json.loads(dataset_types_path.read_text(encoding="utf-8"))

    # Each entry is an object so fields such as units can be added later
    # without changing the file layout.
    for filename, description in descriptions.items():
        dataset_types[filename] = {"description": description}

    # Write a temporary file and swap it in, so an interrupted write never
    # leaves a truncated JSON file behind.
    temporary_path = dataset_types_path.with_name(DATASET_TYPES_FILENAME + ".tmp")
    temporary_path.write_text(
        json.dumps(dataset_types, indent=1, sort_keys=True), encoding="utf-8"
    )
    os.replace(temporary_path, dataset_types_path)
    return dataset_types_path


def explain_dataset(one: object, dataset: str | Path) -> None:
    """Print documentation for an ALF dataset filename or relative path.

    The documentation is read from ``dataset_types.json`` in the cache
    directory of ``one`` (the ``one_root`` the session was exported to), so
    any dataset registered with ``update_dataset_types`` can be explained.
    """
    # Keep only the filename: the JSON file is keyed without collections.
    filename = str(dataset).strip().replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]

    dataset_types_path = Path(one.cache_dir) / DATASET_TYPES_FILENAME
    dataset_types = json.loads(dataset_types_path.read_text(encoding="utf-8"))

    if filename not in dataset_types:
        raise KeyError(f"Unknown dataset {filename!r}")

    print(dataset_types[filename]["description"] or "No documentation available.")
