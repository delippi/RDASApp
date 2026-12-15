#!/usr/bin/env python3
"""Merge RRFS ATMS feeds before spatial averaging, then encode one file per satellite."""

import argparse
import ctypes as ct
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import yaml


SCAN_PERIOD = 8.0 / 3.0
FOV_PERIOD = 0.018
NFOV = 96
NCHANNEL = 22
# The order also determines which complete profile wins a duplicate match.
FEEDS = ("atms", "esatms", "atmsdb")


def select_profiles(timestamp, seconds, fov, latitude, longitude, source):
    """Return a row mask and zero-based scan indices for one satellite."""
    if (np.any((fov < 1) | (fov > NFOV)) or np.any(timestamp < 0)
            or not np.all((seconds >= 0) & (seconds < 60))
            or not np.all(np.abs(latitude) <= 90) or not np.all(np.abs(longitude) <= 360)):
        raise ValueError("Invalid ATMS time, position or field of view")

    # IODA timestamps are whole seconds. Recover the fraction from BUFR SECO.
    # EARS and DBNet report each FOV time, while atms reports scan start.
    start = timestamp + (seconds - np.floor(seconds))
    start -= np.where(source == 0, 0.0, (fov - 1) * FOV_PERIOD)
    if np.ptp(start) > 86400:
        raise ValueError("ATMS times span more than a day in a single RRFS dump")
    scan = np.rint((start - start.min()) / SCAN_PERIOD).astype(np.int64)

    # Input is in priority order. Keep the first row, including within-feed
    # repeats, without sorting the observations passed on to JEDI.
    _, first, inverse = np.unique(scan * NFOV + fov, return_index=True, return_inverse=True)
    winner = first[inverse.reshape(-1)]
    keep = np.arange(len(fov)) == winner

    # Check for conflicting footprints before discarding any rows. NOAA-20
    # geolocation can differ by about 1 km between feeds. Wrap at the dateline.
    dlon = (longitude - longitude[winner] + 180.0) % 360.0 - 180.0
    km = 111.2 * np.hypot(latitude - latitude[winner], dlon * np.cos(np.deg2rad(latitude)))
    if np.any(km > 2.0) or np.any(np.abs(start - start[winner]) > 0.1):
        raise ValueError("Conflicting ATMS scan/FOV matches "
                         f"(max {km.max():.3f} km, {np.max(np.abs(start - start[winner])):.3f} s)")
    return keep, scan[keep]


def remap(scan, fov, channels, antenna):
    """Call the same BUFR-Query Fortran routine as remappedBrightnessTemperature."""
    n = len(scan)
    if (antenna.shape != (n, NCHANNEL) or channels.shape != antenna.shape
            or not np.all(channels == np.arange(1, NCHANNEL + 1))):
        raise ValueError("Expected ATMS channels 1 through 22 for every profile")

    # Use one relative integer time per scan for the FFT only. The original
    # timestamp stays in the container for the JEDI observation time filter.
    times = np.rint(scan * SCAN_PERIOD).astype(np.int64)
    fov = np.ascontiguousarray(fov, dtype=np.int32)
    channels = np.ascontiguousarray(channels, dtype=np.int32)
    bt = np.array(antenna, dtype=np.float32, order="C", copy=True)
    lines = np.empty(n, dtype=np.int32)

    # The bind(C) interface passes the two sizes by value and each C_PTR
    # by reference. C-order (Location, Channel) matches Fortran (Channel, Location).
    average = ct.CDLL("libbufr_query.so").ATMS_Spatial_Average_f
    average.restype = None
    average.argtypes = [ct.c_int, ct.c_int] + [ct.POINTER(ct.c_void_p)] * 5 + [ct.POINTER(ct.c_int)]
    status = ct.c_int(-1)
    arrays = (times, fov, channels, bt, lines)
    average(n, NCHANNEL, *(ct.byref(ct.c_void_p(a.ctypes.data)) for a in arrays), ct.byref(status))
    if status.value or not np.array_equal(lines, scan + 1):
        raise RuntimeError(f"ATMS spatial averaging failed or changed scan assignments ({status.value})")

    # Match the C++ converter's translation of the Fortran missing value.
    bt[bt == np.float32(1.0e11)] = np.finfo(np.float32).max
    return bt


def merge_satellite(data, category, counts):
    """Apply one consistent selection to the metadata and all 22 channels."""
    source = np.repeat(np.arange(len(FEEDS)), counts)
    if not source.size:
        return

    def values(name):
        return data.get(name, category).filled()

    keep, scan = select_profiles(values("timestamp"), values("seconds"),
                                 values("fieldOfViewNumber"), values("latitude"),
                                 values("longitude"), source)
    for index, feed in enumerate(FEEDS):
        accepted = np.count_nonzero(keep & (source == index))
        print(f"ATMS {category[0]} {feed} read={counts[index]} "
              f"kept={accepted} duplicates={counts[index] - accepted}")

    data.apply_mask(keep.astype(np.int32), category)
    bt = remap(scan, values("fieldOfViewNumber"), values("sensorChannelNumber"),
               values("remappedBT"))
    data.replace("remappedBT", bt, category)


def convert(mapping, output, files):
    """Read each dump with its own BUFR tables and share the standard IODA mapping."""
    import bufr
    from bufr.encoders.netcdf import Encoder

    with open(mapping) as stream:
        config = yaml.safe_load(stream)
    variables = config["bufr"]["variables"]
    transform = variables["remappedBT"]["remappedBrightnessTemperature"]
    query = transform["brightnessTemperature"]
    if not query.endswith("/TMANT"):
        raise ValueError("The ATMS mapping must use TMANT for the merged feeds")

    # Defer remapping until after duplicate removal. Only the temporary mapping
    # changes, so the single-feed bufr2netcdf.x configuration remains usable.
    variables["remappedBT"] = {"query": query}
    variables["seconds"] = {"query": transform["obsTime"]["second"], "type": "double"}
    feeds = [feed for feed in FEEDS if files.get(feed) and files[feed].is_file()
             and files[feed].stat().st_size]
    if not feeds:
        raise ValueError("No nonempty ATMS inputs")
    for attr in config["encoder"]["globals"]:
        if attr["name"] == "source":
            attr["value"] = "NCEP ATMS antenna temperature dumps (" + ", ".join(feeds) + ")"

    with NamedTemporaryFile(mode="w", suffix=".yaml", dir=".") as raw:
        yaml.safe_dump(config, raw, sort_keys=False)
        raw.flush()
        data = None
        counts = {}
        for feed in feeds:
            part = bufr.Parser(str(files[feed]), raw.name).parse()
            for cat in part.all_sub_categories():
                counts.setdefault(cat[0], [0] * len(FEEDS))[FEEDS.index(feed)] = part.size(cat)
            if data is None:
                data = part
            else:
                data.append(part)

        for cat in data.all_sub_categories():
            merge_satellite(data, cat, counts[cat[0]])
        data.remove("seconds")
        encoder = Encoder(bufr.encoders.Description(raw.name))
        for dataset in encoder.encode(data, output).values():
            dataset.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mapping")
    parser.add_argument("output")
    for feed in FEEDS:
        parser.add_argument("--" + feed, type=Path)
    args = parser.parse_args()
    convert(args.mapping, args.output, {feed: getattr(args, feed) for feed in FEEDS})
