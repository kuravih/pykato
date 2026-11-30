"""Dataclass wrapper for APRE REVEAL .rvl measurement files.

An .rvl file is HDF5. Top-level XML strings (commondata, graph, inittree) hold the measurement configuration,
the analysis pipeline and the analyses' settings / scalar outputs; HDF5 groups hold the result arrays
(mainresult, rootanalysis and one '{GUID}' group per analysis node).

Typical use::

    m = MeasurementFile.load("measurement.rvl")
    surface_nm = m.remove_terms()          # piston / tilt / power removed, NaN outside the fit aperture
    m.stats.pv, m.zernike.seidel.coma      # values computed by REVEAL
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np

from .zernike import zernike_remove

ABERRATIONS = ("tilt", "power", "astigmatism", "coma", "spherical")
ANGLED = ("tilt", "astigmatism", "coma")

UNIT_KEYS = ("amount", "angle", "current", "intensity", "length", "mass", "solidangle", "temperature", "time")


def _read(g: h5py.Group, key: str, default=None):
    """Read a dataset as a plain Python/numpy value; bytes -> str, Empty -> default."""
    if key not in g:
        return default
    v = g[key][()]
    if isinstance(v, h5py.Empty):
        return default
    if isinstance(v, bytes):
        return v.decode("utf-8")
    if isinstance(v, np.generic):
        return v.item()
    return v


def _read_dict(g: h5py.Group, key: str) -> dict:
    """Datasets of a subgroup; unit names stored as uint8 character arrays are decoded to str."""
    if key not in g:
        return {}
    out = {}
    for k in g[key]:
        if isinstance(g[key][k], h5py.Dataset):
            v = _read(g[key], k)
            out[k] = bytes(v).decode("latin-1") if isinstance(v, np.ndarray) and v.dtype == np.uint8 and v.ndim == 1 else v
    return out


def _length_scales(g: h5py.Group) -> dict[str, float]:
    """unitstore/length table: unit abbreviation -> metres per unit."""
    if "unitstore" not in g or "length" not in g["unitstore"]:
        return {}
    ls = g["unitstore"]["length"]
    return {k: float(_read(ls[k], "scale")) for k in ls if isinstance(ls[k], h5py.Group) and "scale" in ls[k]}


@dataclass
class Axis:
    """Calibration of one result axis (xaxis / yaxis / zaxis group).

    For x/y, pixel_origin and pixel_scale map pixel index to data units; for z, data values are in
    data_units['length'] (e.g. fringes) and length_scale converts them to metres.
    """

    origin: float
    pixel_origin: float
    pixel_scale: float
    data_units: dict[str, str] = field(default_factory=dict)
    display_units: dict[str, str] = field(default_factory=dict)
    unit_dimensions: dict[str, float] = field(default_factory=dict)
    length_scales: dict[str, float] = field(default_factory=dict)  # length unit -> metres, e.g. {'fr': 1.582e-07, 'pix': 6.9e-06}

    @classmethod
    def from_group(cls, g: h5py.Group) -> Axis:
        """Read an axis group (must contain 'pixeltransform')."""
        pt = g["pixeltransform"]
        return cls(origin=_read(g, "origin", 0.0), pixel_origin=_read(pt, "origin", 0.0), pixel_scale=_read(pt, "scale", 1.0), data_units=_read_dict(g, "dataunits"), display_units=_read_dict(g, "displayunits"), unit_dimensions=_read_dict(g, "unitdimensions"), length_scales=_length_scales(g))

    @property
    def length_scale(self) -> float:
        """Metres per data unit of length along this axis (e.g. per fringe for the z axis, per pixel for x/y)."""
        return self.length_scales[self.data_units["length"]]

    def coords(self, n: int, pixel_size: float = 1.0) -> np.ndarray:
        """Physical coordinate of each of n pixels along this axis."""
        return (np.arange(n) - self.pixel_origin) * self.pixel_scale * pixel_size


# ---------------------------------------------------------------- masks


def _bool(e: ET.Element, tag: str) -> bool:
    """True if the child element's text is 'true'."""
    return (e.findtext(tag) or "").strip() == "true"


_MASKOBJECT_COMMON = {"name", "description", "id", "childid", "enabled", "alignmentfeature", "maskingelement", "inverted", "maskbits", "terms", "removable", "floating", "rotationangle", "translationx", "translationy", "scale", "children"}


@dataclass
class MaskObject:
    """A node of a REVEAL mask tree (<maskobject> XML, as in .mask files and the 'mask' keys of an .rvl).

    Leaves are shapes (e.g. 'circle'), inner nodes combine their children ('maskor' = union, 'maskxor' = exclusive or).
    Child translations are relative to the parent. Coordinates are pixel indices (x = column, y = row).
    A shape masks out its interior; 'inverted' masks out the exterior instead.
    """

    type: str
    name: str = ""
    id: str = ""
    enabled: bool = True
    inverted: bool = False
    maskbits: int = 255
    alignment_feature: bool = False
    masking_element: bool = True
    rotation_angle: float = 0.0
    translation: tuple[float, float] = (0.0, 0.0)
    scale: float = 1.0
    params: dict[str, str] = field(default_factory=dict)  # shape-specific fields, e.g. {'radius': '497.826'}
    children: list[MaskObject] = field(default_factory=list)

    @classmethod
    def from_element(cls, e: ET.Element) -> MaskObject:
        """Build the mask tree rooted at a <maskobject> element."""
        ch = e.find("children")
        return cls(type=e.get("type", ""), name=e.findtext("name", ""), id=e.findtext("id", ""), enabled=_bool(e, "enabled"), inverted=_bool(e, "inverted"), maskbits=int(_f(e, "maskbits", 255)), alignment_feature=_bool(e, "alignmentfeature"), masking_element=_bool(e, "maskingelement"), rotation_angle=_f(e, "rotationangle", 0.0), translation=(_f(e, "translationx", 0.0), _f(e, "translationy", 0.0)), scale=_f(e, "scale", 1.0), params={c.tag: (c.text or "") for c in e if c.tag not in _MASKOBJECT_COMMON}, children=[cls.from_element(c) for c in ch.findall("maskobject")] if ch is not None else [])

    @classmethod
    def parse(cls, xml: str | bytes) -> MaskObject:
        """Parse <maskobject> XML text."""
        return cls.from_element(ET.fromstring(xml))

    @classmethod
    def load(cls, path: str | Path) -> MaskObject:
        """Read a REVEAL .mask file."""
        return cls.parse(Path(path).read_bytes())

    @property
    def is_empty(self) -> bool:
        """True for a combiner with no children (masks nothing)."""
        return self.type in ("maskor", "maskxor") and not self.children

    def masked(self, shape: tuple[int, int]) -> np.ndarray:
        """Boolean (H, W) array, True where this mask excludes the pixel."""
        yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]].astype(np.float64)
        return self._masked(xx, yy, 0.0, 0.0)

    def _masked(self, xx: np.ndarray, yy: np.ndarray, ox: float, oy: float) -> np.ndarray:
        """Recursive helper for masked(); (ox, oy) is the parent's accumulated translation."""
        if not self.enabled:
            return np.zeros(xx.shape, dtype=bool)
        cx, cy = ox + self.translation[0], oy + self.translation[1]
        if self.type in ("maskor", "maskxor"):
            if self.rotation_angle != 0 and any(c.translation != (0.0, 0.0) for c in self.children):
                raise NotImplementedError("rotated mask groups are not supported yet")
            m = np.zeros(xx.shape, dtype=bool)
            for c in self.children:
                cm = c._masked(xx, yy, cx, cy)
                m = (m | cm) if self.type == "maskor" else (m ^ cm)
        elif self.type == "circle":
            m = np.hypot(xx - cx, yy - cy) < float(self.params["radius"]) * self.scale
        else:
            raise NotImplementedError(f"mask shape '{self.type}' is not supported yet")
        return ~m if self.inverted else m


def _find_masks(tree: ET.Element, labels: dict[str, str]) -> dict[str, MaskObject]:
    """All <maskobject> values in a key/value tree, keyed '<analysis label>/<key path>'."""
    out = {}

    def rec(e: ET.Element, path: list[str]):
        for k in e.findall("key"):
            p = path + [k.get("name", "")]
            v = k.findtext("value") or ""
            if "<maskobject" in v:
                out["/".join([labels.get(p[0], p[0])] + p[1:])] = MaskObject.parse(v)
            rec(k, p)

    rec(tree, [])
    return out


@dataclass
class Result:
    """A REVEAL result group: data arrays, pixel mask, attached XML (mask, filters, ...) and axis calibrations."""

    data: np.ndarray  # float32 (n, H, W)
    mask: np.ndarray  # uint8 (H, W)
    mask_tree: bytes
    valuetree: str
    mask_xml: str
    filters_xml: str
    features_xml: str
    fiducials_xml: str
    exportformat: int
    x: Axis
    y: Axis
    z: Axis

    @classmethod
    def from_group(cls, g: h5py.Group) -> Result:
        """Read a result group (e.g. 'mainresult')."""
        mt = _read(g, "mask_tree")
        return cls(data=_read(g, "inputdata"), mask=_read(g, "inheritedmask"), mask_tree=bytes(mt) if mt is not None else b"", valuetree=_read(g, "valuetree", ""), mask_xml=_read(g, "mask_string", ""), filters_xml=_read(g, "filter_string", ""), features_xml=_read(g, "feature_string", ""), fiducials_xml=_read(g, "fiducials_string", ""), exportformat=_read(g, "exportformat", 0), x=Axis.from_group(g["xaxis"]), y=Axis.from_group(g["yaxis"]), z=Axis.from_group(g["zaxis"]))

    @property
    def phase(self) -> np.ndarray:
        """First data plane (H, W), in z-axis data units (see z.length_scale)."""
        return self.data[0]

    @property
    def mask_object(self) -> MaskObject | None:
        """The geometric mask attached to this result (mask_tree is a base64 copy of the same XML)."""
        return MaskObject.parse(self.mask_xml) if self.mask_xml else None

    def valid(self, maskbits: int | None = None) -> np.ndarray:
        """True where the pixel is NOT masked out (mask bits mark invalid pixels)."""
        if maskbits is None:
            return self.mask == 0
        return (self.mask & maskbits) == 0

    def extent(self, pixel_size: float = 1.0) -> tuple[float, float, float, float]:
        """(left, right, bottom, top) for matplotlib imshow with origin='lower'."""
        h, w = self.mask.shape
        xc = self.x.coords(w, pixel_size)
        yc = self.y.coords(h, pixel_size)
        return xc[0], xc[-1], yc[0], yc[-1]


@dataclass
class Analysis:
    """An analysis node group ('rootanalysis' or '{GUID}'): its metadata plus its main and array results."""

    name: str
    class_name: str
    description: str
    dataid: int
    enabled: bool
    scriptid: str
    maskbits: int
    prototype: bool
    inputresultname: str
    showonlyaveraged: bool
    usevalidators: bool
    mainresult: Result
    resultarray: Result

    @classmethod
    def from_group(cls, g: h5py.Group) -> Analysis:
        """Read an analysis group (must contain 'mainresult' and 'resultarray')."""
        return cls(name=_read(g, "name", ""), class_name=_read(g, "class", ""), description=_read(g, "description", ""), dataid=_read(g, "dataid", 0), enabled=bool(_read(g, "enabled", 0)), scriptid=_read(g, "scriptid", ""), maskbits=_read(g, "maskbits", 0), prototype=bool(_read(g, "prototype", 0)), inputresultname=_read(g, "inputresultname", ""), showonlyaveraged=bool(_read(g, "showonlyaveraged", 0)), usevalidators=bool(_read(g, "usevalidators", 0)), mainresult=Result.from_group(g["mainresult"]), resultarray=Result.from_group(g["resultarray"]))


# ---------------------------------------------------------------- inittree


def _f(e: ET.Element, tag: str, default=None):
    """Child element's text as float, or default if the child is missing."""
    t = e.findtext(tag)
    return default if t is None else float(t)


@dataclass
class UnitizedValue:
    """A REVEAL <unitizedvalue>: a number with offset, tolerances and the unit dimension it is expressed in."""

    value: float
    offset: float = 0.0
    tolerance_type: int = 0
    low_tolerance: float = 0.0
    high_tolerance: float = 0.0
    unit_dimension: dict[str, float] = field(default_factory=dict)
    modified: str | None = None

    @classmethod
    def parse(cls, xml: str) -> UnitizedValue:
        """Parse <unitizedvalue> XML text."""
        e = ET.fromstring(xml)
        ud = e.find("unitdimension")
        return cls(value=_f(e, "value"), offset=_f(e, "offset", 0.0), tolerance_type=int(_f(e, "tolerancetype", 0)), low_tolerance=_f(e, "lowtolerance", 0.0), high_tolerance=_f(e, "hightolerance", 0.0), unit_dimension={c.tag: float(c.text) for c in ud} if ud is not None else {}, modified=e.findtext("modified"))


def _node(tree: ET.Element, guid: str) -> dict[str, str | None]:
    """Raw <value> text of each direct child key of a node in a valuetree."""
    n = tree.find(f"key[@name='{guid}']")
    if n is None:
        return {}
    return {k.get("name"): k.findtext("value") for k in n.findall("key")}


def _uv(raw: dict, key: str) -> UnitizedValue | None:
    """raw[key] parsed as a UnitizedValue, or None if missing or not XML."""
    t = raw.get(key)
    return UnitizedValue.parse(t) if t and t.lstrip().startswith("<") else None


def _num(raw: dict, key: str) -> float | None:
    """The .value of raw[key] as a UnitizedValue, or None."""
    u = _uv(raw, key)
    return None if u is None else u.value


@dataclass
class SurfaceStats:
    """BasicInterfStatsAnalysis output (vertical values in the file's vertical units)."""

    pv: float
    rms: float
    mean: float
    absmean: float
    peak: float
    valley: float
    num_valid_points: int
    data_width: int
    data_height: int
    x_range: tuple[int, int]
    y_range: tuple[int, int]
    raw: dict[str, UnitizedValue] = field(default_factory=dict, repr=False)

    @classmethod
    def from_raw(cls, raw: dict) -> SurfaceStats:
        """Build from the node's raw key -> value text (see _node)."""
        u = {k: _uv(raw, k) for k in raw}
        v = {k: x.value for k, x in u.items() if x is not None}
        return cls(pv=v["pv"], rms=v["rms"], mean=v["mean"], absmean=v["absmean"], peak=v["peak"], valley=v["valley"], num_valid_points=int(v["numvalidpoints"]), data_width=int(v["datawidth"]), data_height=int(v["dataheight"]), x_range=(int(v["xdatastart"]), int(v["xdataend"])), y_range=(int(v["ydatastart"]), int(v["ydataend"])), raw={k: x for k, x in u.items() if x is not None})


@dataclass
class Aberrations:
    """Grouped aberration magnitudes (vertical data units) with angles in degrees, as reported by REVEAL.

    These are not per-term Zernike coefficients; refit with pykato.zernike.zernike_fit for those.
    """

    tilt: float
    tilt_angle: float
    power: float
    astigmatism: float
    astigmatism_angle: float
    coma: float
    coma_angle: float
    spherical: float

    @classmethod
    def from_raw(cls, raw: dict, prefix: str) -> Aberrations:
        """Read '<prefix><aberration>' and '<prefix><aberration>angle' keys, prefix in ('zernike', 'inputzernike', 'seidel')."""
        kw = {a: _num(raw, prefix + a) for a in ABERRATIONS}
        kw |= {f"{a}_angle": _num(raw, prefix + a + "angle") for a in ANGLED}
        return cls(**kw)

    # Component helpers for the Zernike sets (ZernikeFit.zernike / input_zernike), whose angles are those of the
    # (cos mθ, sin mθ) coefficient pair in pixel coordinates. The Seidel set uses half the astigmatism angle.

    @property
    def tilt_xy(self) -> tuple[float, float]:
        """(x, y) tilt components: Fringe Z2, Z3."""
        a = np.radians(self.tilt_angle)
        return self.tilt * np.cos(a), self.tilt * np.sin(a)

    @property
    def astigmatism_0_45(self) -> tuple[float, float]:
        """(0°, 45°) astigmatism components: Fringe Z5, Z6."""
        a = np.radians(self.astigmatism_angle)
        return self.astigmatism * np.cos(a), self.astigmatism * np.sin(a)

    @property
    def coma_xy(self) -> tuple[float, float]:
        """(x, y) coma components: Fringe Z7, Z8."""
        a = np.radians(self.coma_angle)
        return self.coma * np.cos(a), self.coma * np.sin(a)


@dataclass
class ZernikeFit:
    """ZernikeFitAnalysis settings and outputs: fit unit circle, removed terms and grouped aberrations.

    The file stores no per-term coefficients; the grouped values agree with a 9-term Fringe fit.
    """

    num_terms: int
    removed_terms: list[bool]
    data_diameter: float  # pixels
    unit_circle_center: tuple[float, float]  # pixels
    power_deviation: float
    input_power_deviation: float
    zernike: Aberrations  # after term removal
    input_zernike: Aberrations  # before term removal
    seidel: Aberrations

    @classmethod
    def from_raw(cls, raw: dict) -> ZernikeFit:
        """Build from the node's raw key -> value text (see _node)."""
        n = int(raw.get("numterms") or 0)
        rt = [t.strip() == "true" for t in (raw.get("removeterms") or "").split(",") if t]
        return cls(num_terms=n, removed_terms=rt[:n], data_diameter=_num(raw, "datadiameter"), unit_circle_center=(_num(raw, "unitcirclecenterx"), _num(raw, "unitcirclecentery")), power_deviation=_num(raw, "powerdeviation"), input_power_deviation=_num(raw, "inputpowerdeviation"), zernike=Aberrations.from_raw(raw, "zernike"), input_zernike=Aberrations.from_raw(raw, "inputzernike"), seidel=Aberrations.from_raw(raw, "seidel"))


@dataclass
class PVqSettings:
    """PVqAnalysis settings: target quantile and histogram bin count."""

    target_q: float
    bin_count: int

    @classmethod
    def from_raw(cls, raw: dict) -> PVqSettings:
        """Build from the node's raw key -> value text (see _node)."""
        return cls(target_q=float(raw["targetq"]), bin_count=int(raw["bincount"]))


def _graph_nodes(graph_xml: str) -> dict[str, str]:
    """class name -> node GUID, from the analysis graph."""
    if not graph_xml:
        return {}
    return {a.get("class"): a.get("id") for a in ET.fromstring(graph_xml).iter("analysis")}


@dataclass
class MeasurementFile:
    """A loaded .rvl file: raw XML trees, main result, analysis nodes and the parsed analysis outputs.

    stats / zernike / pvq are None when the file has no node of that analysis class.
    """

    path: Path
    commondata: str
    graph: str
    inittree: str
    main: Result
    root: Analysis
    analyses: dict[str, Analysis | None]
    nodes: dict[str, str] = field(default_factory=dict)  # class name -> GUID
    stats: SurfaceStats | None = None
    zernike: ZernikeFit | None = None
    pvq: PVqSettings | None = None
    masks: dict[str, MaskObject] = field(default_factory=dict)  # non-empty analysis masks, '<class>/<key path>' -> mask

    @classmethod
    def load(cls, path: str | Path) -> MeasurementFile:
        """Read an .rvl file; everything is loaded into memory and the file is closed."""
        path = Path(path)
        with h5py.File(path, "r") as f:
            analyses = {k: Analysis.from_group(f[k]) if "class" in f[k] else None for k in f if k.startswith("{")}
            graph = _read(f, "graph", "")
            inittree = _read(f, "inittree", "")
            nodes = _graph_nodes(graph)
            tree = ET.fromstring(inittree) if inittree else None

            def parsed(cls_name, parser):
                """Apply parser to the inittree node of analysis class cls_name, or None if absent."""
                guid = nodes.get(cls_name)
                raw = _node(tree, guid) if tree is not None and guid else {}
                return parser(raw) if raw else None

            labels = {guid: name for name, guid in nodes.items()}
            masks = {k: m for k, m in _find_masks(tree, labels).items() if not m.is_empty} if tree is not None else {}

            return cls(path=path, commondata=_read(f, "commondata", ""), graph=graph, inittree=inittree, nodes=nodes, masks=masks, stats=parsed("aox::BasicInterfStatsAnalysis", SurfaceStats.from_raw), zernike=parsed("aox::ZernikeFitAnalysis", ZernikeFit.from_raw), pvq=parsed("aox::PVqAnalysis", PVqSettings.from_raw), main=Result.from_group(f["mainresult"]), root=Analysis.from_group(f["rootanalysis"]), analyses=analyses)

    def config(self, *keys: str) -> str | None:
        """Raw string value at a key path in commondata, e.g. config('measurementconfig', 'pixelsize')."""
        node = ET.fromstring(self.commondata)
        for k in keys:
            node = node.find(f"key[@name='{k}']")
            if node is None:
                return None
        v = node.find("value")
        return v.text if v is not None else None

    ZERNIKE_MASK_KEY = "aox::ZernikeFitAnalysis/removedsurface/mask"

    def fit_mask(self) -> np.ndarray:
        """Boolean (H, W), True for pixels the Zernike fit uses: valid data inside the Zernike Fit aperture mask."""
        valid = self.main.valid()
        mask = self.masks.get(self.ZERNIKE_MASK_KEY)
        return valid & ~mask.masked(valid.shape) if mask is not None else valid

    def remove_terms(self, piston: bool = True, tilt: bool = True, power: bool = True, crop: bool = True) -> np.ndarray:
        """Surface in nm with piston / tilt / power removed, NaN outside fit_mask() (or outside valid data if crop=False).

        The terms (Fringe Z1..Z4) are least-squares fitted over fit_mask() on REVEAL's Zernike unit circle,
        which reproduces REVEAL's Zernike Fit coefficients and residual PV/RMS when all three are removed.
        With crop=False the fitted terms are still fitted over fit_mask() but subtracted from every valid pixel.
        """
        if self.zernike is None:
            raise ValueError("file has no Zernike Fit to take the unit circle from")
        r, sel = self.main, self.fit_mask()
        terms = [j for j, on in ((1, piston), (2, tilt), (3, tilt), (4, power)) if on]  # Fringe Z1..Z4
        surface = r.phase.astype(np.float64)
        if terms:
            residual, _ = zernike_remove(surface, terms, center=self.zernike.unit_circle_center, radius=self.zernike.data_diameter / 2, mask=~sel, ordering="fringe")
            surface = residual.data
        return np.where(sel if crop else r.valid(), surface * r.z.length_scale * 1e9, np.nan)

    @property
    def wavelength(self) -> float:
        """Measurement wavelength from commondata/measurementconfig, as stored."""
        return float(self.config("measurementconfig", "wavelength"))

    @property
    def pixel_size(self) -> float:
        """Camera pixel size from commondata/measurementconfig, as stored."""
        return float(self.config("measurementconfig", "pixelsize"))
