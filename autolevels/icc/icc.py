import struct
from typing import Self, cast, Any
from pathlib import Path
from importlib import resources
from PIL import Image
from time import sleep
import re
import os
import numpy as np
import lcms2


TRC_TAGS = 'RedTRC', 'GreenTRC', 'BlueTRC', 'GrayTRC'
CM_TAGS = 'RedMatrixColumn', 'GreenMatrixColumn', 'BlueMatrixColumn'
A2B_TAGS = 'AToB0', 'AToB1', 'AToB2', 'AToB3'
B2A_TAGS = 'BToA0', 'BToA1', 'BToA2', 'BToA3'
sRGB_CM_V2 = [[0.43607, 0.22249, 0.01392],
              [0.38515, 0.71687, 0.09708],
              [0.14307, 0.06061, 0.7141]]
D50 = np.array([0.9642, 1.0, 0.8249])  # ICC D50 PCS illuminant (XYZ)


def description_to_filename(description: str) -> str:
    return description.translate(str.maketrans({
        ' ': '_',
        '/': '-',
        '(': None,
        ')': None})) + '.icc'


class Profile(lcms2.Profile):
    __slots__ = ('_path',)

    def __init__(self, source: Any = None, **kwargs: Any) -> None:
        super().__init__(source, **kwargs)
        self._path = (
            Path(source) if isinstance(source, os.PathLike) or (isinstance(source, str) and Path(source).exists()) else
            None)

    @property
    def path(self) -> Path | None:
        return getattr(self, '_path', None)

    @classmethod
    def open(cls, path: str | os.PathLike[str]) -> Self:
        profile = cast(Self, super().open(path))
        profile._path = Path(path)
        return profile

    def __copy__(self) -> Self:
        new = type(self).from_bytes(self.to_bytes())
        if (path := self.path) is not None:
            new._path = path
        return new

    def __deepcopy__(self, memo: dict) -> Self:
        return self.__copy__()


def inspect_icc_profile(data: bytes) -> dict:
    """
    Quickly parse an ICC profile's header and tag table.

    Returns lists of tags grouped in a dict.
    """
    assert not isinstance(data, lcms2.Profile)  # DEBUG
    data = data.to_bytes() if isinstance(data, Profile) else data
    if len(data) < 132:
        raise ValueError("Data too short to be a valid ICC profile")

    # --- Profile Header Fields ---
    dev_class   = data[12:16].decode("ascii", errors="replace").strip()
    color_space = data[16:20].decode("ascii", errors="replace").strip()
    pcs         = data[20:24].decode("ascii", errors="replace").strip()

    # --- Tag table ---
    (tag_count,) = struct.unpack_from(">I", data, 128)

    tags = set()
    for i in range(tag_count):
        base = 132 + i * 12
        if base + 4 > len(data):
            break
        sig = data[base:base+4].decode("ascii", errors="replace")
        tags.add(sig)

    # --- Check for groups of interest ---
    trc_tags  = {t for t in tags if t in {'rTRC', 'gTRC', 'bTRC', 'kTRC'}}
    cm_tags   = {t for t in tags if t in {'rXYZ', 'gXYZ', 'bXYZ'}}
    atob_tags = {t for t in tags if t.startswith("A2B")}
    btoa_tags = {t for t in tags if t.startswith("B2A")}

    return {
        "class":       dev_class,
        "color_space": color_space,
        "pcs":         pcs,
        "trc_tags":    sorted(trc_tags),
        "cm_tags":     sorted(cm_tags),
        "AToB_tags":   sorted(atob_tags),
        "BToA_tags":   sorted(btoa_tags),
        "all_tags":    sorted(tags),
    }


def is_invertible(profile, is_grayscale):
    if not (profile.is_matrix_shaper or profile.is_clut()):
        return False

    if profile.is_clut():
        return any(profile.has_tag(tag) for tag in {'BToA', 'B2A0', 'B2A1', 'B2A2'})

    if profile.is_matrix_shaper:
        if profile.pcs != 'XYZ':
            return False

        has_trcs = all(f'{x}TRC' in profile.tags for x in 'rgb')
        has_cm = all(f'{x}XYZ' in profile.tags for x in 'rgb')
        gray_conversion_possible = is_grayscale and 'kTRC' in profile.tags

        return gray_conversion_possible or (has_trcs and has_cm)


def get_invertible_intents(profile, is_grayscale):
    """
    Check if ICC profile supports PCS to device transform.

    Returns a list of rendering intents supported in reverse conversion.
    """
    if not isinstance(profile, lcms2.Profile):
        raise ValueError(f"get_invertible_intents: expecting lcms2 profile, got {type(profile)}")
    INTENTS = ['perceptual', 'relative_colorimetric', 'saturation', 'absolute_colorimetric']
    tags = {tag: profile.read_tag_raw(tag) for tag in profile.tags} if hasattr(profile, 'tags') else inspect_icc_profile(profile)

    if profile.color_space in {'XYZ', 'Lab'}:
        # lcms2 can handle XYZ and Lab in both directions without matching tags
        print(f"WARNING: ICC profile {profile.description} has {profile.color_space} color space")
        return INTENTS

    if not is_invertible(profile, is_grayscale):
        return []

    if profile.is_clut():
        indices = [int(tag[3]) for tag in tags if tag.startswith('B2A')]
        return [intent for i, intent in enumerate(INTENTS) if i in indices]
    else:
        return INTENTS


def get_icc_version(data: bytes, return_dict: bool = False) -> str | dict:
    """
    Return the decoded ICC version.

    Parameters:
        return_dict (bool): return a dict with major, minor, patch, version_str, reserved_ok
    """
    if len(data) < 12:
        raise ValueError("Data too short to contain an ICC version field")

    major       =  data[8]
    minor       = (data[9] & 0xF0) >> 4
    patch       =  data[9] & 0x0F
    reserved_ok =  data[10] == 0 and data[11] == 0

    return {
        "major": major,
        "minor": minor,
        "patch": patch,
        "version_str": f"{major}.{minor}.{patch}",
        "reserved_ok": reserved_ok,  # False would indicate a malformed header
    } if return_dict else f"{major}.{minor}.{patch}"


def get_icc_profile(path):
    """Read ICC_Profile parameters from image or ICC files"""
    if Path(path).suffix.lower() in {'.icc', '.icm'}:
        try:
            profile = Profile(path)
            return profile
        except Exception as e:
            print(f"could not read valid ICC profile from {path} ({e})")
            return None
    elif Path(path).is_file():
        # Extract ICC bytes embedded in image files, lcms can't read those
        try:
            with Image.open(path) as img:
                icc_bytes = img.info.get("icc_profile")
        except Exception:
            # If PIL fails to open the image, use tifffile (ony TIFF supports RGB_FLT)
            from tifffile import TiffFile
            with TiffFile(path) as tif:
                icc_tag = tif.pages[0].tags.get(34675)
                icc_bytes = icc_tag.value if icc_tag is not None else None
        if not icc_bytes:
            return None
        profile = Profile(icc_bytes)
        profile._path = Path(path)
        return profile
    else:
        # Try if `path` is a builtin profile description
        profile = None
        description = str(path).replace('RGB built-in', 'RGB')
        resource_path = resources.files('autolevels.data') / description_to_filename(description)

        if resource_path.is_file():
            # autolevels builtin but not lcms2 builtin
            try:
                profile = Profile(resource_path)
            except Exception as e:
                print(f"lcms2 error: {e}")

        elif description in lcms2.Profile.builtins():
            try:
                profile = Profile(description)
            except Exception as e:
                print(f"lcms2 error: {e}")

        else:
            print(f'"{path}" is neither a built-in ICC profile nor an existing file.')

        return profile


def profiles_differ(left_profile, right_profile, rendering_intent='relative_colorimetric'):
    """Test whether two lcms2.Profile instances are equivalent or not.

    Perform fast tests first.
    Only return True if a difference affects transformation.  
    """
    if not (left_profile and right_profile):
        return True

    if left_profile.color_space != right_profile.color_space:
        return True

    if left_profile.pcs != right_profile.pcs:
        return True

    # Compare DescriptionTag's but ignore some appendices like " (our version)"
    descriptions = [p.description for p in (left_profile, right_profile)]
    descriptions = [d.replace(' built-in', '') for d in descriptions]
    descriptions = [re.sub(r" \(.*\)", "", d) for d in descriptions]

    if descriptions[0] == descriptions[1]:
        return False

    if left_profile.compute_id() == right_profile.compute_id():
        return False

    # Compare all tags (takes 0.2 ms)
    ignore = {"desc", "cprt", "dmnd", "dmdd", "tech", "lumi", "chrm", "bkpt"}
    tags_a = set(left_profile.tags) - ignore
    tags_b = set(right_profile.tags) - ignore
    if tags_a != tags_b:
        return True
    if any(left_profile.read_tag_raw(tag) != right_profile.read_tag_raw(tag) for tag in tags_a):
        return True

    # Check if black point compensation may be needed
    if (rendering_intent == 'absolut_colorimetric' and all('bkpt' in tags for tags in (tags_a, tags_b)) and  
        left_profile.read_tag_raw('bkpt') != right_profile.read_tag_raw('bkpt')):
        return True

    # Probe mini color chart to avoid sRGB -> sRGB conversions (takes 6 ms)
    colorchart = np.array([[[10, 10, 10], [240, 10, 10], [10, 240, 10], [10, 10, 240],
                            [128, 128, 128], [240, 240, 10], [240, 10, 240], [10, 240, 240]]], dtype=np.uint8)
    try:
        converted = profile_to_profile(colorchart.astype(np.float32) / 255, left_profile, right_profile, uint8=True)
    except Exception:
        return True
    diff = (converted.astype(np.int16) - colorchart.astype(np.int16))
    return True if np.abs(diff).max() > 1 else False  # ignore roundtrip rounding error of V4 profiles


def decode_trc(raw):
    """
    Decode ICC TRC (Transfer Function) data from bytes

    Args:
        raw: bytes containing ICC TRC data

    Returns:
        Decoding function that maps input values to linear RGB,
        Encoding function that maps linear RGB to target space
    """
    if not raw or len(raw) < 4:
        return None, None
    sig = raw[:4].decode()

    if sig == 'curv':
        # Decode curve parameters
        # Number of parameters is encoded because payload may end with 4-byte-alignment padding
        n_params = struct.unpack('>I', raw[8:12])[0]  # parameter count (uInt32Number)

        if n_params == 0:
            #print("Identity (linear) mapping")
            return (lambda x: x), (lambda x: x)

        if n_params == 1:
            gamma = struct.unpack(f'>{n_params}H', raw[12:16])[0] / 256.0
            #print(f"Gamma curve with exponent {gamma}")

            def fn(x):
                with np.errstate(invalid="ignore"):
                    return np.where(x > 0, np.pow(x, gamma), 0)

            def inv_fn(x):
                with np.errstate(invalid="ignore"):
                    return np.where(x > 0, np.pow(x, 1/gamma), 0)
            return fn, inv_fn

        params = np.frombuffer(raw, dtype='>u2', count=n_params, offset=12) / 65535.0
        #print(f"{n_params} curve points for linear interpolation")

        def fn(x):
            xs = np.linspace(0, 1, n_params)
            ys = params
            return np.interp(x, xs, ys)

        def inv_fn(x):
            ys = np.linspace(0, 1, n_params)
            xs = params
            return np.interp(x, xs, ys)

        return fn, inv_fn

    if sig == 'para':
        # Decode parametric curves
        n_params = len(raw) // 4 - 3
        function_type, *params = struct.unpack(f'>H2x{n_params}i', raw[8:])
        #print(f"Parametric curve of type {function_type} with {n_params} parameters: {params}")

        # Type 0, plain gamma
        if function_type == 0:
            if n_params != 1:
                raise ValueError(f"bad ICC profile: type 0 parametric curve must have exactly 1 parameter, got {n_params}")
            g = params[0] / 65536
            if g <= 0:
                raise ValueError(f"bad ICC profile: type 0 parametric curve must have positive parameter, got {g}")
            if g == 1:
                return (lambda x: x, lambda x: x)
            return (lambda x: x ** g, lambda x: x ** (1 / g))

        # Type 1, clipped gamma
        if function_type == 1:
            if n_params != 3:
                raise ValueError(f"bad ICC profile: type 1 parametric curve must have exactly 3 parameters, got {n_params}")
            g, a, b = (p / 65536 for p in params)
            if g <= 0:
                raise ValueError(f"bad ICC profile: type 1 parametric curve must have positive parameter, got {g}")
            if a <= 0:
                raise ValueError(f"bad ICC profile: type 1 parametric curve must have positive a parameter, got a={a}")
            if g == 1:
                return (lambda x: a * x + b, lambda x: (x - b) / a)
            return get_clipped_gamma_trc(g, a, b)

        # Type 2, clipped gamma with manual offset
        if function_type == 2:
            if n_params != 4:
                raise ValueError(f"bad ICC profile: type 2 parametric curve must have exactly 4 parameters, got {n_params}")
            g, a, b, c = (p / 65536 for p in params)
            if g <= 0:
                raise ValueError(f"bad ICC profile: type 2 parametric curve must have positive parameter, got {g}")
            if a <= 0:
                raise ValueError(f"bad ICC profile: type 2 parametric curve must have positive a parameter, got a={a}")
            return get_clipped_gamma_trc(g, a, b, c)

        # Type 3, classic sRGB-like Gamma function with linear segment
        if function_type == 3 and n_params == 5:
            g, a, b, c, d = (p / 65536 for p in params)
            discontinuity = abs(c * d - (a * d + b) ** g)
            if discontinuity > 1e-4:
                print(f"Warning: ICC profile of type 3 has discontinuity of {discontinuity}")
            return get_gamma_trc(g, a, b, c, d)

        # Type 4
        if function_type == 4 and n_params == 7:
            g, a, b, c, d, e, f = (p / 65536 for p in params)
            discontinuity = abs((a * d + b) ** g + e - c * d - f)
            if discontinuity > 1e-4:
                print(f"Warning: ICC profile of type 4 has discontinuity of {discontinuity}")
            if d < -b / a:
                raise ValueError(f"bad ICC profile: type 4 parametric curve must have d >= -b / a, got d={d}, -b/a={-b/a}")
            return get_7p_trc(g, a, b, c, d, e, f)

    #print("DEBUG para:", len(sig), type(sig), sig == 'para')
    raise NotImplementedError(f"cannot decode TRC of type {sig}")


def get_clipped_gamma_trc(g, a, b, c=0):
    """
    Create a type-1 or type-2 parametric TRC function
    """
    def fn(x):
        """device -> linear"""
        with np.errstate(invalid="ignore"):
            return np.where(
                x >= -b / a,
                (a * x + b) ** g + c,  # raises Warning for ax + b < 0
                c,
            )

    def inv_fn(x):
        """linear -> device"""
        with np.errstate(invalid="ignore"):
            return np.where(
                x >= c,
                ((x - c) ** (1 / g) - b) / a,  # raises Warning for x < 0
                0,
            )

    return fn, inv_fn


def get_gamma_trc(g=2.4, a=1/1.055, b=0.055/1.055, c=1/12.92, d=0.04045):
    """
    Create a gamma TRC function
    """
    def fn(x):
        """sRGB -> linear"""
        with np.errstate(invalid="ignore"):
            return np.where(
                x >= d,
                (a * x + b) ** g,  # raises Warning for x < 0
                c * x,
            )

    def inv_fn(x):
        """linear -> sRGB"""
        threshold = c * d
        linear_slope = 1 / c
        with np.errstate(invalid="ignore"):
            return np.where(
                x >= threshold,
                (x ** (1 / g) - b) / a,  # raises Warning for y < 0
                linear_slope * x,
            )

    return fn, inv_fn


def get_7p_trc(g, a, b, c, d, e, f):
    def fn(x):
        """device -> linear"""
        return np.where(
            x >= d,
            np.power(np.maximum(a * x + b, 0.0), g) + e,
            c * x + f,
        )

    def inv_fn(x):
        """linear -> device"""
        return np.where(
            x >= c * d + f,
            (np.maximum(x - e, 0.0) ** (1 / g) - b) / a,
            (x - f) / c,
        )

    return fn, inv_fn


def get_line_color_chart():
    # Image dimensions
    width = 256
    height = 7

    # Create empty float32 RGB image
    img = np.zeros((height, width, 3), dtype=np.float32)

    # Shared gradient
    g = np.linspace(0.0, 1.0, width, dtype=np.float32)

    # 0. black -> white
    img[0, :, 0] = g
    img[0, :, 1] = g
    img[0, :, 2] = g

    # 1. black -> red
    img[1, :, 0] = g

    # 2. black -> green
    img[2, :, 1] = g

    # 3. black -> blue
    img[3, :, 2] = g

    # 4. cyan -> white
    img[4, :, 0] = g
    img[4, :, 1] = 1.0
    img[4, :, 2] = 1.0

    # 5. magenta -> white
    img[5, :, 0] = 1.0
    img[5, :, 1] = g
    img[5, :, 2] = 1.0

    # 6. yellow -> white
    img[6, :, 0] = 1.0
    img[6, :, 1] = 1.0
    img[6, :, 2] = g

    return img


def infer_gamma(icc_profile, gray=0.5):
    """Infer a gamma value for a profile with linear or gamma-like TRC"""

    GAMMA_22_BUILTIN = {'Best RGB', 'Beta RGB', 'Bruce RGB', 'CIE RGB', 'Don RGB 4',
                        'Ekta Space PS5', 'NTSC RGB', 'PAL/SECAM RGB', 'SMPTE-C RGB', 'Wide Gamut RGB'}

    GAMMA_24_BUILTIN = {'ITU-R BT.709 Reference Display', 'ITU-R BT.2020 Reference Display'}

    LINEAR_BUILTIN = {'Linear Rec709 RGB', 'Linear Rec2020 RGB'}

    if 'srgb' in icc_profile.description.lower():
        return 2.225

    if icc_profile.description == 'Adobe RGB (1998)':
        return 563 / 256

    if icc_profile.description in GAMMA_22_BUILTIN:
        return 2.2

    if icc_profile.description in {'Apple RGB', 'ColorMatch RGB', 'ProPhoto RGB'}:
        return 1.8

    if icc_profile.description in LINEAR_BUILTIN:
        return 1.0

    if icc_profile.description in GAMMA_24_BUILTIN:
        return 2.4

    num_channels = getattr(icc_profile, 'channels', 3)
    data = np.array([gray, 1]).reshape(1, 2, 1).repeat(num_channels, axis=2)

    xyz = lcms2.convert(data, icc_profile, lcms2.Profile('XYZ'))
    Y, Y0 = xyz[0, :, 1]
    gamma = np.log(Y / Y0) / np.log(gray)
    print(f"inferred gamma for {icc_profile.description}: {gamma}")

    return gamma


def convert_curve_gamma(curve, gamma):
    """
    Convert curve from sRGB to input ICC profile with gamma
    """
    curve = curve.reshape(1, 3, 256).transpose(2, 0, 1).astype(np.float64)
    grid_points = np.tile(np.linspace(0, 1, 256, dtype=np.float64)[:, None, None], (1, 1, 3))

    print(f"Converting curve back to input space with gamma {gamma:.2f}")
    #print(f"DEBUG: curve stats before: {curve.dtype} {curve.min()} {curve.max()} {curve.mean()}")
    #np.savez("trcs1.npz", curve_x_rgb=grid_points, curve_y_rgb=curve)

    curve_x_rgb = np.power(grid_points, 2.2 / gamma)
    curve_y_rgb = np.power(curve, 2.2 / gamma)

    # Resample to grid points
    curve = np.stack([np.interp(grid_points[:, :, c], curve_x_rgb[:, 0, c], curve_y_rgb[:, 0, c]) for c in range(3)], axis=-1)

    #print(f"DEBUG: curve stats after inv_trc: {curve.min()} {curve.max()} {curve.mean()}")
    #np.savez("trcs2.npz", curve_x_rgb=grid_points, curve_y_rgb=curve)

    return curve.transpose(1, 2, 0).reshape(1, 1, 768).astype(np.float32)


def convert_curve_profile(curve, input_icc_profile, working_profile, rendering_intent):
    """
    Convert curve from working profile back to input ICC profile
    """
    curve = curve.reshape(1, 3, 256).transpose(2, 0, 1).astype(np.float64)
    grid_points = np.tile(np.linspace(0, 1, 256, dtype=np.float64)[:, None, None], (1, 1, 3))
    print(f"Converting curve back from working to input profile ({input_icc_profile.description})...")
    #print(f"DEBUG: curve stats before: {curve.dtype} {curve.min()} {curve.max()} {curve.mean()}")
    #np.savez("trcs1.npz", curve_x_rgb=grid_points, curve_y_rgb=curve)

    curve_x_rgb = profile_to_profile(grid_points, working_profile, input_icc_profile, rendering_intent)
    #print()
    #print("curve_y transform...")
    curve_y_rgb = profile_to_profile(curve, working_profile, input_icc_profile, rendering_intent)
    #print("curve_y after transform:")
    #print(curve_y_rgb[::64, 0, :])
    #print()

    # Handle grayscale images: GRAY profile -> (256, 1) instead of (256, 1, 3)
    if curve_x_rgb.ndim == 2:
        assert curve_y_rgb.ndim == 2, f'shape mismatch between curve_x {curve_x_rgb.shape} and curve_y {curve_y_rgb.shape}'
        curve_x_rgb = np.tile(curve_x_rgb[..., None], (1, 1, 3))
        curve_y_rgb = np.tile(curve_y_rgb[..., None], (1, 1, 3))

    # Resample to grid points
    curve = np.stack([np.interp(grid_points[:, :, c], curve_x_rgb[:, 0, c], curve_y_rgb[:, 0, c]) for c in range(3)], axis=-1)
    #print("interpolated curve_y:")
    #print(curve[::64, 0, :])
    #print()

    #print(f"DEBUG: curve stats after inv_trc: {curve.min()} {curve.max()} {curve.mean()}")
    #np.savez("trcs2.npz", curve_x_rgb=grid_points, curve_y_rgb=curve)

    return curve.clip(0, 1).transpose(1, 2, 0).reshape(1, 1, 768).astype(np.float32)


def profile_to_profile(array, source_profile, target_profile, rendering_intent='perceptual', uint8=False, uint16=False):
    """Convert image data from one color profile to another using lcms2.

    Args:
        array: Input image data as a numpy array
            Supported dtypes: float16, float32, float64.
        source_profile: Source ICC color profile object with a 'tags' attribute
            containing 'color_space' information.
        target_profile: Target ICC color profile object with a 'tags' attribute
            containing 'color_space' information.
        rendering_intent: Rendering intent for the color transformation.

    Returns:
        numpy.ndarray: The color-transformed array with the same shape as input.

    Raises:
        ValueError: If the transform cannot be created (e.g., incompatible profiles
            or invalid rendering intent).
    """
    assert array.dtype.kind == 'f'

    # lcms2 requires ndim == 3 (last dim interpreted as channels)
    if array.ndim == 2:
        array = array[..., None]

    # Handle mismatch between image shape and input_icc_profile color space
    num_channels = array.shape[2]
    source_profile_space = source_profile.color_space
    target_profile_space = target_profile.color_space
    if source_profile_space == 'GRAY' and num_channels > 1:
        raise ValueError(f'You cannot assign a GRAY ICC profile to a {num_channels}-channel image')
    if source_profile_space != 'GRAY' and num_channels != 3:
        if num_channels == 1:
            print(f"Warning: {source_profile_space} profile assigned to {num_channels}-channel image, treating as RGB")
            array = np.tile(array, (1, 1, 3))
        else:
            raise ValueError(f'You cannot assign a {source_profile_space} ICC profile to a {num_channels}-channel image')
    #print(f"       array before conversion: {array.dtype} {array.shape}")

    dtype_suffix = 'FLT' if array.dtype == np.float32 else 'DBL' if array.dtype == np.float64 else '_HALF_FLT'

    if uint8:
        dtype_suffix = '8'
        array = (array.clip(0, 1) * 255).astype(np.uint8)
    elif uint16:
        dtype_suffix = '16'
        array = (array.clip(0, 1) * 65535).astype(np.uint16)

    try:
        transform = lcms2.Transform(source_profile, f"{source_profile_space}_{dtype_suffix}",
                                    target_profile, f"{target_profile_space}_{dtype_suffix}",
                                    intent=rendering_intent.upper(),
                                    )
    except Exception as e:
        raise ValueError(f"Transform impossible from {source_profile.description} to {target_profile.description} ({rendering_intent}): {e}")

    try:
        # Split conversion to work around lcms2 GIL issue (takes only 6 % longer)
        # Note: input and output array have different shapes if one profile is GRAY, the other RGB
        # Probe output shape on the first line
        first_line = transform.apply(np.ascontiguousarray(array[0]))
        out = np.empty((array.shape[0], *first_line.shape), dtype=first_line.dtype)
        out[0] = first_line

        for i in range(1, array.shape[0]):
            out[i] = transform.apply(np.ascontiguousarray(array[i]))
            sleep(0)  # one GIL release per chunk, not per line
        array = out
        if target_profile.color_space == 'GRAY' and array.ndim == 3 and array.shape[2] == 1:
            array = array[..., 0]
        return array

    except Exception as e:
        raise ValueError(f'lcms2 failed to transform from {source_profile.description} to {target_profile.description} '
              f'({rendering_intent}, {dtype_suffix}): {e}')
