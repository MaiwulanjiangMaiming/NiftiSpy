"""Create tiny synthetic reference volumes and verify them with the TypeScript readers."""

import json
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.pixels import apply_modality_lut
from pydicom.uid import (
    CTImageStorage,
    EnhancedCTImageStorage,
    ExplicitVRLittleEndian,
    generate_uid,
)
import SimpleITK as sitk


def reference(values, affine=None):
    """Produce expected planes independently, with data indexed as t,z,y,x."""
    data = np.asarray(values)
    data = data.reshape((1,) * (4 - data.ndim) + data.shape)
    result = {
        "shape": data.shape[::-1],
        "frames": [
            {
                axis: [plane.ravel().tolist() for plane in np.moveaxis(frame, dim, 0)]
                for dim, axis in enumerate(("axial", "coronal", "sagittal"))
            }
            for frame in data
        ],
    }
    if affine is not None:
        result["affine"] = affine[:3].tolist()
    return result


def numpy_cases(directory):
    data = np.arange(120).reshape(2, 3, 4, 5)
    cases = {}
    for rank, base in [(3, data[0]), (4, data)]:
        expected = reference(base)
        for order, source in [("C", base), ("F", base.T)]:
            for dtype in ["<i2", ">i2", "<f2", "<f4", "<f8", "|u1", "<i8", ">f4"]:
                array = np.array(source, order=order, dtype=dtype)
                tag = dtype.replace(">", "BE").replace("<", "LE").replace("|", "")
                stem = f"ctrl-{rank}d-{order}-{tag}"
                for suffix, writer in [
                    (".npy", np.save),
                    ("-stored.npz", np.savez),
                    ("-deflate.npz", np.savez_compressed),
                ]:
                    writer(directory / (stem + suffix), array)
                    cases[stem + suffix] = expected
    return cases


def dicom_cases(directory, cases):
    for name, pixels, signed, bits in [
        ("signed12.dcm", [0x800, 0xFFF, 0x7FF], 1, 12),
        ("rescale.dcm", [0, 1024, 2048], 0, 16),
    ]:
        path = directory / name
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid(entropy_srcs=[name])
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset(str(path), {}, file_meta=meta, preamble=bytes(128))
        ds.SOPClassUID = meta.MediaStorageSOPClassUID
        ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        ds.Modality = "CT"
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.SamplesPerPixel = 1
        ds.Rows, ds.Columns = 1, len(pixels)
        ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, bits, bits - 1
        ds.PixelRepresentation = signed
        ds.PixelSpacing = [1, 1]
        ds.SliceThickness = 1
        ds.ImagePositionPatient = [0, 0, 0]
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        if not signed:
            ds.RescaleSlope, ds.RescaleIntercept = 1, -1024
        ds.PixelData = np.asarray(pixels, dtype="<u2").tobytes()
        ds.save_as(path, enforce_file_format=True)
        saved = pydicom.dcmread(path)
        cases[name] = reference(
            apply_modality_lut(saved.pixel_array, saved), np.diag([-1, -1, 1, 1])
        )

    # A functional group must never silently fall back to unit spacing.
    ds = pydicom.dcmread(directory / "rescale.dcm")
    ds.SOPClassUID = ds.file_meta.MediaStorageSOPClassUID = EnhancedCTImageStorage
    ds.NumberOfFrames = 2
    ds.PixelData *= 2
    shared = Dataset()
    measures = Dataset()
    measures.PixelSpacing = [2, 1.5]
    measures.SliceThickness = 3
    shared.PixelMeasuresSequence = [measures]
    ds.SharedFunctionalGroupsSequence = [shared]
    ds.save_as(directory / "groups.dcm", enforce_file_format=True)


def other_cases(directory):
    cases = {}
    dicom_cases(directory, cases)
    data = np.arange(12, dtype=np.float32).reshape(3, 2, 2)
    affine = np.diag([1.5, 2.0, 3.0, 1.0])
    affine[:3, 3] = [10, -15, 5]
    for name in ("geom.mgh", "geom.mgz"):
        path = directory / name
        nib.save(nib.freesurfer.mghformat.MGHImage(data, affine), path)
        saved = nib.load(path)
        cases[name] = reference(saved.get_fdata().T, saved.affine)

    image = sitk.GetImageFromArray(data.T)
    image.SetDirection((0, -1, 0, 1, 0, 0, 0, 0, 1))
    image.SetSpacing((1.5, 2, 3))
    image.SetOrigin((1, 2, 3))
    for name in ("rotation.mha", "rotation.nrrd", "rotation.nhdr"):
        sitk.WriteImage(image, str(directory / name))

    vectors = np.arange(12, dtype=np.uint8).reshape(1, 2, 3, 2)
    for name in ("channels.mha", "channels.nrrd"):
        sitk.WriteImage(
            sitk.GetImageFromArray(vectors, isVector=True), str(directory / name)
        )

    (directory / "skipped.nrrd").write_bytes(
        b"NRRD0005\ndimension: 3\ntype: uchar\nsizes: 3 1 1\nencoding: raw\nbyte skip: 2\n\n"
        + bytes([250, 251, 1, 2, 3])
    )
    element = b"DimSize = 3 1 1\nElementType = MET_USHORT\nElementDataFile = LOCAL\n"
    prefix = b"ObjectType = Image\nNDims = 3\n"
    (directory / "msb.mha").write_bytes(
        prefix
        + b"BinaryData = True\nBinaryDataByteOrderMSB = True\n"
        + element
        + np.array([1, 2, 3], dtype=">u2").tobytes()
    )
    (directory / "ascii.mha").write_bytes(
        prefix + b"BinaryData = False\n" + element + b"10 20 30\n"
    )

    raw = data.reshape(2, 2, 3)
    mrc = sitk.GetImageFromArray(raw)
    mrc.SetOrigin((12, 8, 3))
    mrc.SetSpacing((1.5, 2, 3))
    sitk.WriteImage(mrc, str(directory / "origin.mrc"))
    sub = bytearray((directory / "origin.mrc").read_bytes())
    struct.pack_into("<3i", sub, 28, 6, 4, 4)  # Full-cell MX/MY/MZ for a cropped image
    (directory / "sub.mrc").write_bytes(sub)

    for name in (
        "rotation.mha",
        "rotation.nrrd",
        "rotation.nhdr",
        "skipped.nrrd",
        "msb.mha",
        "ascii.mha",
        "origin.mrc",
        "sub.mrc",
    ):
        saved = sitk.ReadImage(str(directory / name))
        axes = np.asarray(saved.GetDirection()).reshape(3, 3) @ np.diag(
            saved.GetSpacing()
        )
        matrix = np.column_stack([axes, saved.GetOrigin()])
        if name.startswith("rotation"):
            matrix = np.diag([-1, -1, 1]) @ matrix  # LPS to RAS
        cases[name] = reference(
            sitk.GetArrayFromImage(saved),
            matrix if name.startswith("rotation") or name.endswith(".mrc") else None,
        )

    np.savez_compressed(directory / "many.npz", epoch=1, vol=raw)
    cases["many.npz"] = reference(raw)
    np.save(directory / "labels.npy", np.arange(2**24, 2**24 + 3, dtype=np.int64))
    return cases


def main():
    print(
        "NumPy",
        np.__version__,
        "NiBabel",
        nib.__version__,
        "pydicom",
        pydicom.__version__,
        "SimpleITK",
        sitk.Version_VersionString(),
        flush=True,
    )
    with TemporaryDirectory(prefix="niftispy-qa-") as temporary:
        directory = Path(temporary)
        manifest = {"numpy": numpy_cases(directory), "other": other_cases(directory)}
        (directory / "references.json").write_text(
            json.dumps(manifest), encoding="utf-8"
        )
        # Keep the extension's materialization cache inside the disposable directory too.
        env = dict(os.environ, TMPDIR=temporary, TEMP=temporary, TMP=temporary)
        subprocess.run(
            ["node", str(Path(__file__).with_name("check-formats.mjs")), temporary],
            env=env,
            check=True,
        )


if __name__ == "__main__":
    main()
