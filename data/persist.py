import torch
import gzip
from monai.data import PersistentDataset
from monai.utils import look_up_option
from monai.data.utils import SUPPORTED_PICKLE_MOD
import tempfile
from pathlib import Path
import shutil
import sys
import warnings
from copy import deepcopy


class CompressedPersistentDataset(PersistentDataset):
    def __init__(self, *args, compression_level=9, **kwargs):
        """
        A version of MONAI's PersistentDataset that compresses cached data using gzip.

        Args:
            *args: Arguments passed to PersistentDataset.
            compression_level (int): The compression level for gzip, from 0-9.
            **kwargs: Keyword arguments passed to PersistentDataset.
        """
        super().__init__(*args, **kwargs)
        self.compression_level = compression_level

    def _cachecheck(self, item_transformed):
        """
        A function to cache the expensive input data transform operations
        so that huge data sets (larger than computer memory) can be processed
        on the fly as needed, and intermediate results written to disk for
        future use. This version compresses the data before writing to disk.

        Args:
            item_transformed: The current data element to be mutated into transformed representation

        Returns:
            The transformed data_element, either from cache, or explicitly computing it.
        """
        hashfile = None
        if self.cache_dir is not None:
            data_item_md5 = self.hash_func(item_transformed).decode("utf-8")
            data_item_md5 += self.transform_hash
            hashfile = self.cache_dir / f"{data_item_md5}.pt.gz"

        if hashfile is not None and hashfile.is_file():  # cache hit
            try:
                with gzip.open(hashfile, 'rb') as f:
                    return torch.load(f, weights_only=False)
            except PermissionError as e:
                if sys.platform != "win32":
                    raise e
            except RuntimeError as e:
                if "Invalid magic number; corrupt file" in str(e):
                    warnings.warn(f"Corrupt cache file detected: {hashfile}. Deleting and recomputing.")
                    hashfile.unlink()
                else:
                    raise e
            except EOFError:
                warnings.warn(f"Corrupt cache file (EOFError) detected: {hashfile}. Deleting and recomputing.")
                hashfile.unlink()


        _item_transformed = self._pre_transform(deepcopy(item_transformed))  # keep the original hashed
        if hashfile is None:
            return _item_transformed
        try:
            # NOTE: Writing to a temporary directory and then using a nearly atomic rename operation
            #       to make the cache more robust to manual killing of parent process
            #       which may leave partially written cache files in an incomplete state
            with tempfile.TemporaryDirectory() as tmpdirname:
                temp_hash_file = Path(tmpdirname) / hashfile.name
                with gzip.open(temp_hash_file, 'wb', compresslevel=self.compression_level) as f:
                    torch.save(
                        obj=_item_transformed,
                        f=f,
                        pickle_module=look_up_option(self.pickle_module, SUPPORTED_PICKLE_MOD),
                        pickle_protocol=self.pickle_protocol,
                    )
                if temp_hash_file.is_file() and not hashfile.is_file():
                    # On Unix, if target exists and is a file, it will be replaced silently if the user has permission.
                    # for more details: https://docs.python.org/3/library/shutil.html#shutil.move.
                    try:
                        shutil.move(str(temp_hash_file), hashfile)
                    except FileExistsError:
                        pass
        except PermissionError:  # project-monai/monai issue #3613
            pass
        return _item_transformed
