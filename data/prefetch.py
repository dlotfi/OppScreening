import torch


class CudaPrefetcher:
    def __init__(self, loader, device):
        self.loader = loader
        self.dataset = loader.dataset  # to make dataset accessible
        self.sampler = loader.sampler  # to make sampler accessible
        self.device = device
        self.stream = torch.cuda.Stream(device=self.device)

        self.cfg = self.loader.cfg
        self.split_config = self.loader.split_config
        self.logger = self.loader.logger
        self.debug = self.loader.debug
        self.category_names = self.loader.category_names

    def __iter__(self):
        self.iter = iter(self.loader)
        self.next_batch = None
        self._preload()
        return self

    def __next__(self):
        if self.next_batch is None:
            raise StopIteration
        torch.cuda.current_stream().wait_stream(self.stream)
        batch = self.next_batch
        self._preload()
        return batch

    def _to_device(self, obj):
        if torch.is_tensor(obj):
            return obj.to(self.device, non_blocking=True)
        if isinstance(obj, (list, tuple)):
            return type(obj)(self._to_device(o) for o in obj)
        if isinstance(obj, dict):
            return {k: self._to_device(v) for k,v in obj.items()}
        return obj

    def _preload(self):
        try:
            batch = next(self.iter)
        except StopIteration:
            self.next_batch = None
            return
        with torch.cuda.stream(self.stream):
            self.next_batch = self._to_device(batch)

    def __len__(self):
        return len(self.loader)
