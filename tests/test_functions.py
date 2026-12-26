import pytest
from autolevels import make_comment
from autolevels.autolevels import next_free_path, check_exiftool
from autolevels.export.darktable import (
    fit_rgb_curves, compute_monotone_hermite_slopes, hermite_eval,
    create_basic_xmp, check_missing, append_rgbcurve_history_item, local_name, check_darktable_version)
from autolevels.icc.icc import get_icc_profile, description_to_filename, profiles_differ, Profile, is_invertible, infer_gamma
from autolevels import process_channel
from PIL import Image
import numpy as np
from pathlib import Path
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
import lcms2


RANDOM_VERSION = "3.14.15"
namespaces = {
    'rdf': 'http://www.w3.org/1999/02/22-rdf-syntax-ns#',
    'darktable': 'http://darktable.sf.net/',
    'xmpMM': 'http://ns.adobe.com/xap/1.0/mm/',
}


@pytest.fixture
def minimal_image():
    """Create a minimal PIL.Image for testing."""
    img = Image.new('RGB', (10, 10), 'white')
    return img


def test_make_comment():
    """Tests calling make_comment"""


def test_make_comment_with_no_existing_comment(minimal_image):
    cli_params = "--example"
    result = make_comment(minimal_image.info, RANDOM_VERSION, cli_params)

    assert result == f"autolevels {RANDOM_VERSION}, params: --example"


def test_make_comment_with_existing_comment(minimal_image):
    minimal_image.info['comment'] = b"Existing comment"

    cli_params = "--example"
    result = make_comment(minimal_image.info, RANDOM_VERSION, cli_params)

    assert result == f"Existing comment\nautolevels {RANDOM_VERSION}, params: --example"


def test_make_comment_with_non_decodable_comment(minimal_image):
    minimal_image.info['comment'] = b"\x80\x81\x82"

    cli_params = "--example"
    result = make_comment(minimal_image.info, RANDOM_VERSION, cli_params)

    assert result == f"autolevels {RANDOM_VERSION}, params: --example"


def get_support_curves():
    curves = np.zeros((3, 256), dtype=np.float32)
    gammas = 1.8, 0.9, 0.2
    for c, gamma in enumerate(gammas):
        for i in range(256):
            curves[c, i] = np.clip((i / 240.0) ** gamma - 4/256, 0, 1)
        # print(sum(curves[c] == 0), sum(curves[c] == 1))
    support = np.linspace(0, 1, 256, dtype=np.float32)
    return support, curves


def test_fit_rgb_curves_linear():
    support, curves = get_support_curves()
    MAX_POINTS = (10, 30)
    MAX_ERROR = 2e-4
    for max_points in MAX_POINTS:
        results = fit_rgb_curves(curves, max_points=max_points, max_error=MAX_ERROR)
        assert len(results) == 3  # channels
        for ch, ch_result in enumerate(results):
            assert isinstance(ch_result, np.ndarray)
            assert ch_result.shape[1] == 2  # x, y

            # calculate max fit error
            # with given MAX_POINTS, one max_err should be below, one above MAX_ERROR
            x, y = ch_result[:, 0], ch_result[:, 1]
            m = compute_monotone_hermite_slopes(x, y)
            y_fit = hermite_eval(support, x, y, m)
            assert len(y_fit) == 256
            max_err = (np.abs(y_fit - curves[ch])).max()
            assert (max_err <= MAX_ERROR) or (ch_result.shape[0] == max_points)
            if max_points == 30:
                assert max_err <= MAX_ERROR, f'max_points: {max_points}, max_err: {max_err}'
            else:
                assert max_err > MAX_ERROR, f'max_points: {max_points}, max_err: {max_err}'


def test_create_basic_xmp_writes_file(tmp_path):
    xmp_file = tmp_path / "test.xmp"

    with Image.open("images/lübeck.jpg") as pil_img:
        input_path = Path(pil_img.filename)
        exif = pil_img.getexif()
        create_basic_xmp(xmp_file, input_path, exif)

        assert xmp_file.exists()

        # Verify proper UTF-8 encoding
        with open(xmp_file, 'r', encoding='utf-8') as f:
            content = f.read()

        # Verify content of basic XMP
        tree = ET.parse(xmp_file)
        root = tree.getroot()
        description = root.find('.//rdf:Description', namespaces)

        mtime = datetime.fromtimestamp(Path("images/lübeck.jpg").stat().st_mtime, tz=timezone.utc).strftime("%Y:%m:%d %H:%M:%S.%f")[:-3]
        assert description.get('{http://ns.adobe.com/exif/1.0/}DateTimeOriginal') == mtime
        assert description.get('{http://ns.adobe.com/xap/1.0/mm/}DerivedFrom') == Path(pil_img.filename).name
        assert description.get('{http://darktable.sf.net/}import_timestamp') != '-1'

        missing, rgbcurve_num, history_end = check_missing(xmp_file)
        assert missing == {'iop_order_list', 'auto_presets', 'history_basic_hash', 'history_current_hash'}
        assert rgbcurve_num == '4', f'{rgbcurve_num}'  # anticipating default presets applied
        assert history_end == '5', f'{history_end}'  # anticipating default presets applied

        # Test append_rgbcurve_history_item() using created basic XMP file
        support, curves = get_support_curves()
        icc_profile = get_icc_profile('sRGB')
        print(icc_profile.description)
        append_rgbcurve_history_item(xmp_file, curves, input_path=input_path, exif=exif, icc_profile=icc_profile,
                                     new_xmp_file=None, export_version='5.4')

    # Verify content of final XMP
    tree = ET.parse(xmp_file)
    root = tree.getroot()
    description = root.find('.//rdf:Description', namespaces)

    assert description.get('{http://darktable.sf.net/}auto_presets_applied') == '1'
    assert description.get('{http://darktable.sf.net/}history_end') == '5'
    assert description.get('{http://darktable.sf.net/}iop_order_version') == '0'
    assert 'rgbcurve,1,colorin,0' in description.get('{http://darktable.sf.net/}iop_order_list')

    missing, rgbcurve_num, history_end = check_missing(xmp_file)
    assert len(missing) == 0
    assert description.get('{http://darktable.sf.net/}history_basic_hash') == '33e4711b8f6644f5f8c2a164fa3f94cd'
    try:
        # test current_hash for latest darktable version
        #assert description.get('{http://darktable.sf.net/}history_current_hash') == 'd06eaf8dbebdf58471664e35460cef9a'  # hash from darktable 4.8
        #assert description.get('{http://darktable.sf.net/}history_current_hash') == '6cbed05a9150be22123901a023a7ca8c'  # hash from darktable 5.2
        assert description.get('{http://darktable.sf.net/}history_current_hash') == '962f41dc722c7e52a3b43d5a5b9c9f92'  # hash from darktable 5.4
    except AssertionError:
        from shutil import copy
        copy(xmp_file, 'wrong_current_hash.xmp')
        print(f"Copied xmp file with wrong current_hash for latest version to {'wrong_current_hash.xmp'} for debugging")
        print("To get current_hash from a new darktable version, remove the hash from this file and copy it to lübeck.jpg.xmp.")
        print("Then delete the .config/darktable folder, launch the new darktable version and import lübeck.jpg.")
        print("Then update the above assert with the generated current_hash value.")
        raise

    xmp_file.unlink()  # Clean up after test

    # Test with Adobe RGB icc file
    icc_profile = get_icc_profile('autolevels/data/Adobe_RGB_1998.icc')
    assert icc_profile.path.exists()
    append_rgbcurve_history_item(xmp_file, curves, input_path=input_path, exif=exif, icc_profile=icc_profile, new_xmp_file=None, export_version='5.4')
    tree = ET.parse(xmp_file)
    root = tree.getroot()
    description = root.find('.//rdf:Description', namespaces)
    assert description.get('{http://darktable.sf.net/}history_basic_hash') == '0f9b5fb92690a1db2a86cc1fe367bf5d'

    xmp_file.unlink()  # Clean up after test


def test_check_darktable_version():
    with pytest.raises(ValueError):
        check_darktable_version('invalid')
    with pytest.raises(ValueError):
        check_darktable_version('4.7.9')
    assert check_darktable_version('6.0') is None


def test_append_rgbcurve_history_item():
    xmp_file = Path("test.xmp")
    if xmp_file.exists():
        xmp_file.unlink()  # Ensure file does not exist before test
    assert not xmp_file.exists()

    with Image.open("images/adobeRGB.jpg") as pil_img:
        support, curves = get_support_curves()
        exif = pil_img.getexif()
        input_path = Path(pil_img.filename)
        embedded_profile = get_icc_profile(input_path)
        append_rgbcurve_history_item(xmp_file, curves, input_path=input_path, exif=exif, icc_profile=embedded_profile, new_xmp_file=None)

    # Verify content of final XMP
    tree = ET.parse(xmp_file)
    root = tree.getroot()

    description = root.find('.//rdf:Description', namespaces)
    history_data = []
    history_seq = root.find('.//darktable:history/rdf:Seq', namespaces)
    if history_seq is not None:
        for li in history_seq.findall('rdf:li', namespaces):
            entry_data = {}

            for key, value in li.items():
                local_key = local_name(key)
                entry_data[local_key] = value

            history_data.append(entry_data)

    assert description.get('{http://darktable.sf.net/}history_basic_hash') == "02d4cdbda625305c5e181669466f51d2"
    for li in history_data:
        if li['operation'] == 'colorin':
            assert li['params'] == "gz48eJzjZBgFowABWAbaAaNgwAEAMNgADg=="

    xmp_file.unlink()  # Clean up after test


@pytest.mark.parametrize(
    "existing, expected",
    [
        ([], "test_al1.jpg"),
        (["test_al9.jpg"], "test_al10.jpg"),
        (["test_al10.jpg"], "test_al11.jpg"),
    ],
)
def test_next_free_path(tmp_path, existing, expected):
    for name in existing:
        (tmp_path / name).touch()

    result = next_free_path(tmp_path, stem="test", suf="_al?.jpg")

    assert result == tmp_path / expected
    assert result.name not in existing


def test_process_channel():
    a = np.array([[5, 128, 255]], dtype=np.uint8)
    channel = Image.fromarray(a)
    L = np.array([[0., 0., 0.]])
    pix_black = 0
    pix_white = 0
    bp, wp = process_channel(pix_black, pix_white, channel, L, norm=None)
    assert bp == 5
    assert wp == 255
    pix_white = 0.4
    bp, wp = process_channel(pix_black, pix_white, channel, L, norm=None)
    assert bp == 5
    assert wp == 128


def test_description_to_filename():
    assert description_to_filename('Adobe RGB (1998)') == 'Adobe_RGB_1998.icc'
    assert description_to_filename('PAL/SECAM RGB') == 'PAL-SECAM_RGB.icc'


def test_profiles_differ():
    srgb = get_icc_profile('autolevels/data/sRGB.icc')
    srgb_preference = get_icc_profile('autolevels/data/sRGB_v4_ICC_preference.icc')
    lcms2_srgb = lcms2.Profile('sRGB')
    assert profiles_differ(srgb_preference, lcms2_srgb)
    assert not profiles_differ(srgb, lcms2_srgb)
    
    # lcms2 builtin Rec.709 and Rec.2020 differ from the official ICC released files that AL uses.
    # Hence, they should be treated as non-equivalent.
    lcms2_rec709 = lcms2.Profile('Rec.709')
    al_rec709 = get_icc_profile('autolevels/data/Rec709_RGB.icc')
    if profiles_differ(lcms2_rec709, al_rec709):
        assert description_to_filename('Rec.709') != 'Rec709_RGB.icc'
    else:
        print("Update test_profiles_differ: normalize Rec709 file names")
        assert description_to_filename('Rec.709') == 'Rec709_RGB.icc'


def test_Profile_class():
    profile_path = 'autolevels/data/sRGB.icc'
    p1 = get_icc_profile('sRGB')
    p2 = Profile(profile_path)
    p3 = get_icc_profile('images/adobeRGB.jpg')
    assert type(p1) is Profile
    assert type(p2) is Profile
    assert type(p3) is Profile
    assert isinstance(p1.path, Path)
    assert isinstance(p2.path, Path)
    assert isinstance(p3.path, Path)
    assert p1.path.samefile(Path(profile_path))
    assert not profiles_differ(p3, Profile('Adobe RGB (1998)'))
    assert profiles_differ(p2, p3)
    data = p1.to_bytes()
    assert Profile.from_bytes(data).path is None


def test_is_invertible():
    for name in lcms2.Profile.builtins():
        p = Profile(name)
        if p.description.startswith('NULL'):
            # converts RGB to all-zeros gray image
            continue
        elif p.is_matrix_shaper or 'B2A0' in p.tags:
            assert is_invertible(p, is_grayscale=False), name
        else:
            assert not is_invertible(p, is_grayscale=False)
    for icc_file in Path('autolevels/data').glob('*.icc'):
        p = Profile(icc_file)
        assert is_invertible(p, is_grayscale=False)
        assert p.path.samefile(icc_file)


def test_infer_gamma():
    for name in lcms2.Profile.builtins():
        continue
        if name in {'Lab', 'Lab v2', 'NULL'}:
            continue
        p = lcms2.Profile(name)
        p.description = 'Test Profile'

        # reference values, for non-gamma TRCs valid for gray=0.5
        gamma = (
            2.6 if name in {'DCI-P3'} else
            2.4 if name in {'ITU-R BT.709 Reference Display', 'ITU-R BT.2020 Reference Display'} else
            1.945696584509065 if name in {'Rec.2020', 'Rec.709'} else
            2.2 if name in {'Best RGB', 'Beta RGB', 'Bruce RGB', 'CIE RGB', 'Don RGB 4',
                            'Ekta Space PS5', 'NTSC RGB', 'PAL/SECAM RGB', 'SMPTE-C RGB', 'Wide Gamut RGB'} else
            563 / 256 if name == 'Adobe RGB (1998)' else
            2.2240399701572753 if 'sRGB' in name or name == 'Display P3' else
            2.4407873121429575 if name in {'ECI RGB v2'} else
            1.8 if name in {'Apple RGB', 'ColorMatch RGB', 'ProPhoto RGB'} else
            1.0 if name in {'Linear Rec709 RGB', 'Linear Rec2020 RGB', 'XYZ'} else
            999
        )
        print()
        inferred_gamma = infer_gamma(p)
        print(f"{name}: gamma = {gamma:.6f}, inferred = {inferred_gamma:.6f}, error = {inferred_gamma - gamma:.3e}")
        np.testing.assert_allclose(inferred_gamma, gamma, atol=0.1 if 'sRGB' in name else 1e-6, rtol=0)


    gamma = 1.8
    gray_space = lcms2.spaces.ColorSpace(
        n_channels=1,
        to_xyz=lambda v: np.repeat(v ** gamma, 3, axis=-1),
        from_xyz=lambda xyz: xyz[..., 1:2] ** (1 / gamma),
        name=f"Gray gamma={gamma} TRC",  # not assigned to `Profile.description`
    )
    p = lcms2.Profile(gray_space)
    name = p.description

    print()
    inferred_gamma = infer_gamma(p)
    print(f"{name}: gamma = {gamma:.6f}, inferred = {inferred_gamma:.6f}, error = {inferred_gamma - gamma:.3e}")
    np.testing.assert_allclose(inferred_gamma, gamma, atol=1e-3, rtol=0)  # custom CS less accurate

    gray_space = lcms2.spaces.get('gray')
    gray_space.gamma = 1.8
    p = lcms2.Profile(gray_space)
    name = p.description

    print()
    inferred_gamma = infer_gamma(p)
    print(f"{name}: gamma = {gamma:.6f}, inferred = {inferred_gamma:.6f}, error = {inferred_gamma - gamma:.3e}")
    np.testing.assert_allclose(inferred_gamma, gamma, atol=1e-5, rtol=0)  # builtin CS more accurate


def fake_exiftool(tmp_path, body):
    script = tmp_path / "exiftool"
    script.write_text(f"#!/bin/sh\n{body}\n")
    script.chmod(0o755)
    return script

def test_fake_exiftool(tmp_path):
    assert check_exiftool(fake_exiftool(tmp_path, "echo 13.69")) is None

@pytest.mark.parametrize("body, expected", [
    ("echo LIBSYSTEMD_254 not found >&2; exit 127", "LIBSYSTEMD_254"),
    ("echo garbage", "Unexpected"),
    ("exec sleep 30", "did not answer"),
])
def test_broken_exiftool(tmp_path, body, expected):
    assert expected in check_exiftool(fake_exiftool(tmp_path, body), timeout=1)

def test_missing_exiftool(tmp_path):
    assert "could not be started" in check_exiftool(tmp_path / "nope")