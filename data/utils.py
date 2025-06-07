from utils import get_filename_from_meta


def get_filename_from_data(data_item):
    if hasattr(data_item, 'meta') and data_item.meta:
        return get_filename_from_meta(data_item.meta)
    return "Unknown Filename"


def get_key(data_item, key):
    return f"_{key}"
