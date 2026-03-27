import re
import xarray as xr
import os
import fsspec
from pathlib import Path
from typing import Any, Dict
from kedro.io import AbstractDataset

class XarrayMultiFileDataset(AbstractDataset):
    """Custom Kedro dataset to handle multiple xarray files (just for reading)"""
    def __init__(
        self, 
        filepath: str, 
        load_args: dict = None,

    ):
        self._filepath = filepath
        self._load_args = load_args or {}

    def _describe(self):
        return dict(filepath=self._filepath, load_args=self._load_args)

    def _load(self) -> xr.Dataset:
        return xr.open_mfdataset(
            self._filepath,
            combine="by_coords",
            **self._load_args,
        )

    def _save(self, data: xr.Dataset) -> None:
        raise NotImplementedError("Saving not supported")


class NetCDFPartitionedDataset(AbstractDataset):
    """
    Single catalog entry for partitioned NetCDF files.
    Uses <partition> as wildcard in filepath template.
    
    Saves: dict[str, xr.Dataset] -> one file per key
    Loads: all matching files merged via open_mfdataset
    """
    def __init__(self, filepath, load_args=None, save_args=None):
        self._filepath = filepath
        self._load_args = load_args or {}
        self._save_args = save_args or {}

        # Split into directory and filename template
        p = Path(filepath)
        self._dir = p.parent
        self._filename_template = p.name  # e.g. 'swc_<partition>.nc'

    def _describe(self) -> dict:
        return dict(
            filepath = self._filepath,
            load_args = self._load_args,
            save_args = self._save_args,
        )
    
    def _resolve(self, partition_id: str) -> Path:
        filename = self._filename_template.replace('<partition>', str(partition_id))
        return self._dir / filename

    def _glob_pattern(self) -> str:
        return re.sub(r'<[^>]+>', '*', self._filename_template)

    def _load(self) -> xr.Dataset:
        files = sorted(self._dir.glob(self._glob_pattern()))
        if not files:
            raise FileNotFoundError(f"No files matching {self._glob_pattern()} in {self._dir}")
        return xr.open_mfdataset(files, **self._load_args)

    def _save(self, data: dict[str, xr.Dataset]) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        for partition_id, ds in data.items():
            ds.to_netcdf(self._resolve(partition_id), **self._save_args)


class XarrayZarrDataset(AbstractDataset[xr.Dataset, xr.Dataset]):
    """Custom Kedro dataset to handle xarray <-> Zarr I/O."""
    def __init__(
        self,
        filepath: str | Path,
        load_args: Dict[str, Any] | None = None,
        save_args: Dict[str, Any] | None = None,
    ):
        """Initialize the dataset.

        Args:
            filepath: Filepath to the Zarr store (can be local or S3 via fsspec).
            load_args: Keyword arguments passed to `xarray.open_zarr`.
            save_args: Keyword arguments passed to `xarray.to_zarr`.
        """
        self._filepath = str(filepath)
        self._load_args = load_args or {"consolidated": True}
        self._save_args = save_args or {"mode": "w"}

    def _describe(self) -> Dict[str, Any]:
        return dict(
            filepath=self._filepath, 
            load_args=self._load_args, 
            save_args=self._save_args
        )

    def _load(self) -> xr.Dataset:
        return xr.open_zarr(self._filepath, **self._load_args)

    def _save(self, data: xr.Dataset) -> None:
        # Apply default chunking if user didn’t specify
        chunking = self._save_args.pop("chunks", None)
        if not os.path.exists(self._filepath) or self._save_args['mode'] == 'w':
            self._save_args.pop("append_dim", None)
            data = data.chunk(chunking)
        #if chunking:
            #chunks = {key: val for key, val in chunking.items() if key in data.dims}
        #    data = data.chunk(chunking)    
        data.to_zarr(self._filepath, **self._save_args)

    def _exists(self) -> bool:
        # A Zarr store is a directory or object prefix
        return Path(self._filepath).exists()


class NetCDFPartitionedDataset(AbstractDataset):
    """
    Single catalog entry for partitioned NetCDF files.
    Uses <partition> as wildcard in filepath template.
    
    Saves: dict[str, xr.Dataset] -> one file per key
    Loads: all matching files merged via open_mfdataset
    """
    def __init__(self, filepath, load_args=None, save_args=None):
        self._filepath = filepath
        self._load_args = load_args or {}
        self._save_args = save_args or {}

        # Split into directory and filename template
        p = Path(filepath)
        self._dir = p.parent
        self._filename_template = p.name  # e.g. 'swc_<partition>.nc'

    def _describe(self) -> dict:
        return dict(
            filepath = self._filepath,
            load_args = self._load_args,
            save_args = self._save_args,
        )
    
    def _resolve(self, partition_id: str) -> Path:
        filename = self._filename_template.replace('<partition>', str(partition_id))
        return self._dir / filename

    def _glob_pattern(self) -> str:
        return re.sub(r'<[^>]+>', '*', self._filename_template)

    def _load(self) -> xr.Dataset:
        files = sorted(self._dir.glob(self._glob_pattern()))
        if not files:
            raise FileNotFoundError(f"No files matching {self._glob_pattern()} in {self._dir}")
        return xr.open_mfdataset(files, **self._load_args)

    def _save(self, data: dict[str, xr.Dataset]) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        for partition_id, ds in data.items():
            ds.to_netcdf(self._resolve(partition_id), **self._save_args)