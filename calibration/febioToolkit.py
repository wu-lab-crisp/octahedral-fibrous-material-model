import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Callable
from xml.dom import minidom

import numpy as np
import pandas as pd
import pyvista as pv
import trimesh
from matplotlib import pyplot as plt
from meshio import Mesh
from numpy.typing import ArrayLike
from rich.console import Console
from rich.syntax import Syntax
from scipy.interpolate import UnivariateSpline, interp1d

# Mapping from FEBio element types to meshio element types
MESH_MAPPING = {
    "hex8": "hexahedron",  # 8-node hexahedral element
    "hex20": "hexahedron20",  # 20-node hexahedral element (higher-order)
    "hex27": "hexahedron27",  # 27-node hexahedral element (higher-order)
    "quad4": "quad",  # 4-node quadrilateral element
    "tet4": "tetra",  # 4-node tetrahedral element
    "tet10": "tetra10",  # 10-node tetrahedral element (higher-order)
    "tri3": "triangle",  # 3-node triangular element
    "tri6": "triangle6",  # 6-node triangular element (higher-order)
    "line2": "line",  # 2-node line element
    "line3": "line3",  # 3-node line element (higher-order)
}


PART_ID = "PART"


@dataclass
class mapParam:
    """
    Data class to specify mapped parameter for FEBio material model specifications.

    :param str mtype: type of the map, choose from (`map`: numerical, `math`: expression)
    :param str mval: value of the map, either the name of the field (type: `map`) or the expression (type: `math`)
    :raises ValueError: Invalid map type
    """

    mtype: str
    mval: str

    def __post_init__(self):
        # two options allowed by FEBio, map is numeric field, math is based on expression
        if self.mtype not in ("math", "map"):
            raise ValueError(f"Invalid param type: '{self.mtype}'. Must be 'math' or 'map'.")


def logFileParser(
    fname: str, columns: list[int] | int | None = None
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Parse log file and read the data to a numpy array.

    Note: The first column in log file is always node/elem id and is ignore.
    Use indices according to *Data card in log file in 0-based indexing. Example-

    *Data  = Sx;Sy;Sz;Ex;Ey;Ez;Fxx;Fxy;Fxz;Fyx;Fyy;Fyz;Fzx;Fzy;Fzz
    To read Sx, Sz, Fxx, Ex, use columns=[0, 2, 6, 3] or columns=6 first 6 columns.


    :param str fname: target log file name
    :param list[int] | int | None columns: indices of column to read, or target no of columns (int), or None to read all columns
    :return tuple[np.ndarray, np.ndarray, dict]: data array, time points, and a mapping of variable names to indices
    """
    frames = list()
    # create col ids. Note: first column is node/element id
    if columns is not None:
        col_ids = columns if isinstance(columns, list) else list(range(columns))
        data_map = dict()
    else:
        col_ids = list()

    data_map = dict()
    time_points = list()
    with open(fname, "r") as f:
        lines = f.readlines()
        dframe = list()
        el_ids = list()
        for line in lines:
            if line.startswith("*Step"):
                if len(dframe):
                    frames.append(np.asarray(dframe)[np.argsort(el_ids)][:, col_ids])
                    dframe.clear()
                    el_ids.clear()
            # first time we encounter *Data, we parse the variable names and column ids
            elif line.startswith("*Data"):
                if len(data_map) > 0:  # cols already parsed, continue
                    continue
                # parse the variable names from the line
                var_names = line.strip().split("=")[1].strip().split(";")
                if columns is None:  # read the column ids
                    col_ids = list(range(len(var_names)))
                for i, vname in enumerate(var_names):  # create data map
                    if i in col_ids:
                        data_map[vname.strip()] = col_ids.index(i)
            elif line.startswith("*Time"):
                time_pt = line.strip().split("=")[1].strip()
                time_points.append(float(time_pt))  # add the time
            else:
                dline = [float(x) for x in line.strip().split()]
                el_ids.append(dline[0])  # necessary if there are multiple parts/partitions
                dframe.append(dline[1:])
        if len(dframe):
            frames.append(np.asarray(dframe)[np.argsort(el_ids)][:, col_ids])

    assert len(time_points) == len(frames), "Failed to parse time/data properly"
    return np.asarray(frames), np.asarray(time_points), data_map


class FEBwriter:
    def __init__(self, ref_fname: str) -> None:
        self.ref_fname = ref_fname
        self.tree = ET.parse(ref_fname)
        self.console = Console()
        self.mesh: Mesh

        self.require_remapping: bool = False
        self.node_mapping: np.ndarray

        self.elem_db: dict[str, tuple[str, np.ndarray]] = dict()
        self.surf_db: dict[str, tuple[str, np.ndarray]] = dict()
        self.node_db: dict[str, np.ndarray] = dict()
        self.node_sets: dict[str, np.ndarray] = dict()
        self.element_sets: dict[str, np.ndarray] = dict()

    # %% loggers and misc
    def logError(self, msg: str, func_id: str):
        raise RuntimeError(f"@{func_id}: {msg} ... in file: {self.ref_fname}")

    def logInfo(self, msg: str, func_id: str):
        print(f"[i] @ {func_id}: {msg} ... for file {self.ref_fname} [{time.asctime()}]")

    def reset(self):
        self.tree = ET.parse(self.ref_fname)

    def prettify_xml(self, xml_string: str) -> str:  # prettifier
        parsed = minidom.parseString(xml_string)
        return "\n".join([line for line in parsed.toprettyxml(indent="\t").splitlines() if line.strip()])

    def sprintSection(self, tag: str) -> None:
        """
        Prints out the Level 1 section defined by `tag` to terminal.

        :param str tag: target tag, e.g., Material
        :raises KeyError: tag not found in file/L1
        """
        sec = self.tree.getroot().find(tag)
        if sec is None:
            raise KeyError(f"<{tag}> tag not in FEB file (L1): {self.ref_fname}!")

        sec_str = ET.tostring(sec, encoding="unicode")

        sec_str = self.prettify_xml(sec_str)
        syntax = Syntax(sec_str, "xml", theme="solarized-dark", line_numbers=True)
        self.console.print(f"--- <{tag}> ---")
        self.console.print(syntax)
        self.console.print(f"--- </{tag}> ---")

    # %% readers

    def readNodes(self, autofix_node_numbering: bool = False) -> dict[str, np.ndarray]:
        """
        Read nodes from the FEB file.

        :return dict[str, np.ndarray]: dict of part name: node coordinates array
        """
        node_db = dict()

        mesh = self.tree.getroot().find("Mesh")
        if mesh is None:
            self.logError("Cant find <Mesh> section", "readNodes")

        node_parts = mesh.findall("Nodes")
        if node_parts is None:
            self.logError("Cant find <Nodes> section", "readNodes")

        for part in node_parts:
            part_name = part.attrib["name"]
            node_data = part.findall("node")
            if node_data is None:
                self.logError("Cant find <node> elements in <Nodes>", "readNodes")

            node_list = list()
            nids_extracted = list()
            for node in node_data:
                nid = int(node.attrib["id"]) - 1  # Extract the node id & shift by 1
                nids_extracted.append(nid)
                coords = str(node.text).strip().split(",")
                node_list.append([nid] + [float(coord) for coord in coords])

            node_arr = np.asarray(node_list, dtype="float")
            node_arr = node_arr[np.argsort(node_arr[:, 0]), :]

            if not np.array_equal(nids_extracted, np.arange(min(nids_extracted), max(nids_extracted) + 1)):
                if autofix_node_numbering is False:
                    self.logError(
                        f"Bad node IDs for part: {part_name}, missing nodes or bad numbering", "readNodes")

                else:
                    print("Warning: Node IDs are not contiguous. A mapping will be created to handle this.")
                    print(
                        f"Extracted cases:: min: {min(nids_extracted)}, max: {max(nids_extracted)}")
                    print(f"Length of unique nids: {len(set(nids_extracted))}")
                    expected_nids = set(range(min(nids_extracted), max(nids_extracted) + 1))
                    print(f"Missing: {expected_nids - set(nids_extracted)}")
                    print("------------------------------")

                    self.require_remapping = True
                    orig = node_arr[:, 0].astype(np.int64)  # old ids
                    new = np.arange(orig.size, dtype=np.int64)  # contiguous new ids

                    # mapping[k] gives the new id for original id k, -1 for missing
                    self.node_mapping = np.full(orig.max() + 1, -1, dtype=np.int64)
                    self.node_mapping[orig] = new

            node_db.update({part_name: node_arr})
        return node_db

    def readElements(self) -> dict[str, tuple[str, np.ndarray]]:
        """
        Read element information from FEB file.

        :return dict[str, list]: element information read by the func.
        """
        mesh = self.tree.getroot().find("Mesh")
        if mesh is None:
            self.logError("Cant find <Mesh> section", "readElements")

        elem_db = {}
        for elem_sec in mesh.findall("Elements"):
            elem_type = elem_sec.attrib["type"]  # Get the element type (e.g., hex8, quad4)
            part_name = elem_sec.attrib.get("name", "Unknown")  # Get the part name (if available)
            elem_data = elem_sec.findall("elem")
            if elem_data is None:
                self.logError(f"No <elem> under type {elem_type}", "readElements")

            elem_list = []
            for elem in elem_data:
                # Convert to zero-based indexing
                # Extract the element id & shift by 1
                elem_id = int(elem.attrib["id"])
                node_ids = [int(nid) for nid in str(elem.text).strip().split(",")]
                elem_list.append([elem_id] + node_ids)

            # Store elements as {name: [cellType, connectivity]}
            elem_db[part_name] = [MESH_MAPPING[elem_type], np.asarray(elem_list, dtype="int") - 1]

        if self.require_remapping:  # map the elements
            for part_name, (elem_type, elem_arr) in elem_db.items():
                # map the node ids in connectivity
                elem_db[part_name][1][:, 1:] = self.node_mapping[elem_arr[:, 1:]]

        return elem_db

    def readSurfaces(self, surf_type: str = "tri3") -> dict[str, tuple[str, np.ndarray]]:
        """
        Read surface information from feb file. The surface type must be specified properly for this to work.

        :param str surf_type: surface type, defaults to 'tri3'
        :return dict[str, list]: surface information read by the func.
        """
        mesh = self.tree.getroot().find("Mesh")
        if mesh is None:
            self.logError("Cant find <Mesh> section", "readElements")

        surf_db = {}
        for surf in mesh.findall("Surface"):
            surf_name = surf.attrib.get("name", "Unknown")  # Get the part name (if available)
            surf_data = surf.findall(surf_type)
            if surf_data is None:
                self.logError(f"No <{surf_type}> under surface: {surf_name}", "readSurfaces")

            surf_list = []
            for facet in surf_data:
                # Convert to zero-based indexing
                surf_id = int(facet.attrib["id"])  # Extract the surface id
                node_ids = [int(nid) for nid in str(facet.text).strip().split(",")]
                surf_list.append([surf_id] + node_ids)

            # Store elements as {name: [cellType, connectivity]}
            surf_db[surf_name] = [MESH_MAPPING[surf_type], np.asarray(surf_list, dtype="int") - 1]

        if self.require_remapping:  # map the elements
            for part_name, (_, elem_arr) in surf_db.items():
                # map the node ids in connectivity
                surf_db[part_name][1][:, 1:] = self.node_mapping[elem_arr[:, 1:]]

        return surf_db

    def readNodeSets(self) -> dict[str, np.ndarray]:
        mesh = self.tree.getroot().find("Mesh")
        if mesh is None:
            raise ValueError("Mesh tag not found in the XML file.")

        node_sets = dict()
        node_set_data = mesh.findall("NodeSet")
        for ns in node_set_data:
            assert ns.text is not None, f"NodeSet {ns.attrib['name']} has no node IDs specified."
            ns_name = ns.attrib["name"]
            # print(f"Reading node set: {ns_name}")
            node_ids = [int(nid) - 1 for nid in ns.text.strip().split(",")]
            node_sets[ns_name] = np.asarray(node_ids, dtype=int)

        if self.require_remapping:
            for ns_name, ns_nodes in node_sets.items():
                node_sets[ns_name] = self.node_mapping[ns_nodes]

        # convert to np arrays
        for ns_name, ns_nodes in node_sets.items():
            node_sets[ns_name] = np.asarray(ns_nodes, dtype=int)

        return node_sets

    def readElementSets(self) -> dict[str, np.ndarray]:
        mesh = self.tree.getroot().find("Mesh")
        if mesh is None:
            raise ValueError("Mesh tag not found in the XML file.")

        element_sets = dict()
        element_set_data = mesh.findall("ElementSet")
        for es in element_set_data:
            assert es.text is not None, f"ElementSet {es.attrib['name']} has no element IDs specified."
            es_name = es.attrib["name"]
            element_ids = [int(eid) - 1 for eid in es.text.strip().split(",")]
            element_sets[es_name] = np.asarray(element_ids, dtype=int)

        if self.require_remapping:  # map the elements
            for es_name, es_elems in element_sets.items():
                element_sets[es_name] = self.node_mapping[es_elems]

        # convert to np arrays
        for es_name, es_elems in element_sets.items():
            element_sets[es_name] = np.asarray(es_elems, dtype=int)

        return element_sets

    def readMesh(self, surf_type: str | None = None, autofix_node_numbering: bool = False) -> Mesh:
        """
        Read mesh defined in the feb file. The surface type must be specified properly for this to read the surface facets.

        :param str surf_type: surface type used to read the surface information, defaults to None (surface info not read)
        :return Mesh: meshio object holding the mesh information
        """
        # NOTE this may need changes based on how mesh data is actually stored in FEB file, i.e., by part or by elem type?
        # read nodes from FEB file
        node_db = self.readNodes(autofix_node_numbering=autofix_node_numbering)
        elem_db = self.readElements()  # read elements from FEB file
        self.elem_db = elem_db
        self.node_db = node_db
        self.logInfo(f"Read nodes ({len(node_db)}) and elements from FEB file", "readMesh")

        # Prepare cells and cell_data for meshio
        cells = []
        cell_data = {PART_ID: []}  # Initialize cell_data for part names
        for part_name, (cell_type, connectivity) in elem_db.items():
            connectivity = connectivity[:, 1:]  # remove the elem id columns
            cells.append((cell_type, connectivity))
            # Add part name for each element
            cell_data[PART_ID].append([part_name] * len(connectivity))

        if surf_type is not None:
            facets = self.readSurfaces(surf_type=surf_type)  # read surface facets from FEB file
            self.surf_db = facets
            for surf_name, (cell_type, connectivity) in facets.items():
                connectivity = connectivity[:, 1:]  # remove the facet id columns
                cells.append((cell_type, connectivity))
                cell_data[PART_ID].append([surf_name] * len(connectivity))
        else:
            self.logInfo("Surface mesh data not read (surface_type is None)", "readMesh")

        self.node_sets = self.readNodeSets()
        self.element_sets = self.readElementSets()
        # Combine all nodes into a single array
        nodes = np.vstack([ndb[:, 1:] for ndb in node_db.values()])
        # Create the meshio.Mesh object
        self.mesh = Mesh(points=nodes, cells=cells, cell_data=cell_data)
        return self.mesh

    # %% modifiers
    def transformPart(
        self, part_name: str, shift: np.ndarray | None, scale: np.ndarray | None = None, F: np.ndarray | None = None
    ):
        """
        Apply a transformation matrix to a specific part of the mesh.

        The nodes of the parts will be transformed as `x = shift + dot(F, x)`.

        :param str part_name: Name of the part to transform
        :param np.ndarray shift: 3D shift vector, 1x3, defaults to None (no shift)
        :param np.ndarray scale: 3D scale vector, 1x3, defaults to None (no scale)
        :param np.ndarray F: 3x3 transformation matrix, defaults to None (no transform)
        :raises RuntimeError: If the part is not found in the mesh
        """

        if self.mesh is None:
            self.logError("Mesh not loaded.", "transformPart")

        node_db = self.readNodes()
        nxyz = node_db.get(part_name, None)
        if nxyz is None:
            self.logError(f"Part {part_name} not found in mesh nodes.", "transformPart")

        if shift is None and scale is None and F is None:
            self.logInfo("No transformation applied (all parameters are None)", "transformPart")
            return None

        if shift is not None:
            nxyz += shift.reshape(1, 3)
        if scale is not None:
            nxyz *= scale.reshape(1, 3)
        if F is not None:
            nxyz = (F @ np.append(nxyz, 1).T).T

        self.writePartNodes(nxyz, part_name)

    def writePartNodes(self, narr: np.ndarray, part_name: str):
        """
        Overwrite the nodes for the specified part.

        :param np.ndarray narr: nodal coordinate, Nx3
        :param str part_name: target part name
        """
        mesh = self.tree.getroot().find("Mesh")
        if mesh is None:
            self.logError("Cant find <Mesh> section", "writePartNodes")

        node_parts = mesh.findall("Nodes")
        if node_parts is None:
            self.logError("Cant find <Nodes> section", "writePartNodes")

        for idx, node_sec in enumerate(node_parts):  # iterate over the parts
            if node_sec.get("name") == part_name:
                node_sec_write = ET.Element("Nodes", {"name": part_name})
                all_nodes = node_sec.findall("node")
                nids_replaced = list()
                for i, node in enumerate(all_nodes):
                    nid = int(node.get("id"))  # type: ignore
                    node_leaf = ET.Element("node", {"id": str(nid)})
                    node_leaf.text = f"{narr[i, 0]}, {narr[i, 1]}, {narr[i, 2]}"
                    node_sec_write.append(node_leaf)
                    nids_replaced.append(nid)
                nids_replaced_arr = np.asarray(nids_replaced, dtype=int)
                # check for contiguity
                if not np.array_equal(
                    nids_replaced_arr, np.arange(
                        nids_replaced_arr.min(), nids_replaced_arr.max() + 1)
                ):
                    self.logError("Bad node IDs, missing one or more nodes", "writePartNodes")

                mesh.insert(idx, node_sec_write)
                mesh.remove(node_sec)

                self.logInfo(
                    f"Replaced {len(nids_replaced)} nodes for part {part_name}", "writePartNodes")

    def addMaterialMixture(
            self,
            mat_id: str,
            mat_name: str,
            mat_types: list[str],
            mat_params: list[dict],
            fib_types: list[str | None],
            fib_params: list[dict],
            density: float = 1,
            mat_axes_type: str | None = None,
            mat_axes_data: dict = dict()):
        """
        Add a material mixture to the FEB file. See addMaterial for details on parameters.

        : param str mat_id: Material ID
        : param str mat_name: Material name
        : param list[str] mat_types: List of material types
        : param list[dict] mat_params: List of material parameters
        : param list[str | None] fib_types: List of fiber types(use None element if not applicable)
        : param list[dict] fib_params: List of fiber parameters(use empty dict if not applicable)
        : param float density: Material density, defaults to 1
        : param str | None mat_axes_type: Material axes type, defaults to None
        : param dict mat_axes_data: Material axes data as dict, defaults to empty dict
        : raises self.logError: If required parameters are missing
        : raises KeyError: If material with the same ID already exists
        """
        # Create the <material> element
        mixture = ET.Element("material", {"id": str(
            mat_id), "name": mat_name, "type": "solid mixture"})
        print(f"Creating solid mixture w/ {len(mat_types)} matarials")

        # set density
        param = ET.SubElement(mixture, "density")
        param.text = str(density)

        # Add material parameters
        for mtype, mparams, ftype, fparams in zip(mat_types, mat_params, fib_types, fib_params):
            solid = ET.SubElement(mixture, "solid", attrib={"type": mtype})
            for key, value in mparams.items():
                if isinstance(value, mapParam):
                    param = ET.SubElement(solid, key, {"type": value.mtype})
                    param.text = value.mval
                else:
                    param = ET.SubElement(solid, key)
                    param.text = str(value)
            if ftype is not None:
                fib_axes = ET.SubElement(solid, "fiber", {"type": ftype})
                assert isinstance(fparams, dict), f"Missing fib params for {mtype}:{ftype}"
                for key, value in fparams.items():
                    if isinstance(value, mapParam):
                        param = ET.SubElement(fib_axes, key, {"type": value.mtype})
                        param.text = value.mval
                    else:
                        param = ET.SubElement(fib_axes, key)
                        param.text = str(value)

        if mat_axes_type is not None:
            if mat_axes_data is None:
                raise self.logError(f"Required mat_axes_data is missing", "addMaterialMixture")

            mat_axes = ET.SubElement(mixture, "mat_axis", {"type": mat_axes_type})
            for key, value in mat_axes_data.items():
                if isinstance(value, mapParam):
                    param = ET.SubElement(mat_axes, key, {"type": value.mtype})
                    param.text = value.mval
                else:
                    param = ET.SubElement(mat_axes, key)
                    param.text = str(value)

        # Check if a material with the same ID already exists
        mat_sec = self.tree.getroot().find("Material")
        if mat_sec is None:
            raise KeyError(f"<Material> tag not in FEB file: {self.ref_fname}!")

        existing_material = mat_sec.find(f"./material[@id='{mat_id}']")
        if existing_material is not None:
            print(f"Removing existing material <{mat_name}> at id: <{mat_id}>")
            mat_sec.remove(existing_material)

        print(f"Adding new mixture material <{mat_name}> (id: {mat_id})")
        mat_sec.append(mixture)

    def replacePart(self, part_name: str, elem_type: str, part_connectivity: np.ndarray):
        """
        Replace the element connectivity for a part in the FEB file.

        :param str part_name: target part name
        :param str elem_type: element type of the part, e.g., hex8, tet4, etc.
        :param np.ndarray part_connectivity: new element connectivity for the part, shape (num_elems, num_nodes_per_elem)
        :raises KeyError: If the part is not found in the mesh
        """
        mesh = self.tree.getroot().find("Mesh")
        if mesh is None:
            self.logError("Cant find <Mesh> section", "replacePart")

        elem_parts = mesh.findall("Elements")
        if elem_parts is None:
            self.logError("Cant find <Elements> section", "replacePart")

        for idx, elem_sec in enumerate(elem_parts):  # iterate over the parts
            if elem_sec.get("name") == part_name:
                elem_sec_write = ET.Element("Elements", {"type": elem_type, "name": part_name})
                for conn in part_connectivity:
                    # element id, shift by 1 for FEBio
                    elem_leaf = ET.Element("elem", {"id": str(conn[0] + 1)})
                    elem_leaf.text = ", ".join(str(nid + 1) for nid in conn[1:])
                    elem_sec_write.append(elem_leaf)

                mesh.insert(idx, elem_sec_write)
                mesh.remove(elem_sec)

                self.logInfo(
                    f"Replaced {len(part_connectivity)} elements for part {part_name}", "replacePart")

    def addMaterial(
        self,
        mat_id: str,
        mat_name: str,
        mat_type: str,
        params: dict,
        fiber_type: str | None = None,
        fiber_params: dict | None = None,
        density: float = 1,
        mat_axes_type: str | None = None,
        mat_axes_data: dict | None = None,
    ):
        """
        Add / replace material model information in the feb file.

        In FEBio, material models are defined under the < Material > tag.
        Each material is defined by a unique `id`, `name`, and `type`.
        The material parameters are specified as sub - elements under the material tag,
        see the FEBio documentation for details.

        The `fiber_type` and `fiber_data` parameters are used to define material
        axes(e.g., fiber directions) if applicable. Both `fiber_type` and `fiber_data`
        must also be provided and must be compatible with FEBio specifications if fiber
        information is necessary for the model. For instance, for fiber directions
        defined by angles, `fiber_type` could be "angles" and `fiber_data` could
        contain angle values as {'theta': val, 'phi': val}.

        The values in the dictionaries `params` and `fiber_data` can either be
        direct numerical values or instances of the `mapParam` class to indicate
        mapped parameters.

        : param str mat_id: material id
        : param str mat_name: name of the material
        : param str mat_type: material type
        : param dict params: material params as dictionary
        : param str | None fiber_type: material axes type, e.g., angle, defaults to None
        : param dict fiber_params: material axes data as dict, defaults to dict()
        : param float density: material density, defaults to 1
        : param str | None mat_axes_type: material axes type, defaults to None
        : param dict | None mat_axes_data: material axes data as dict, defaults to None
        """
        # Create the <material> element
        material = ET.Element("material", {"id": str(mat_id), "name": mat_name, "type": mat_type})
        # set density
        param = ET.SubElement(material, "density")
        param.text = str(density)
        # Add material parameters
        for key, value in params.items():
            if isinstance(value, mapParam):
                param = ET.SubElement(material, key, {"type": value.mtype})
                param.text = value.mval
            else:
                param = ET.SubElement(material, key)
                param.text = str(value)

        # Add mat_axis if provided
        if fiber_type is not None:
            if fiber_params is None:
                raise self.logError(f"Required fiber_data is missing", "addMaterial")

            fib_axes = ET.SubElement(material, "fiber", {"type": fiber_type})
            for key, value in fiber_params.items():
                if isinstance(value, mapParam):
                    param = ET.SubElement(fib_axes, key, {"type": value.mtype})
                    param.text = value.mval
                else:
                    param = ET.SubElement(fib_axes, key)
                    param.text = str(value)

        if mat_axes_type is not None:
            if mat_axes_data is None:
                raise self.logError(f"Required mat_axes_data is missing", "addMaterial")

            mat_axes = ET.SubElement(material, "mat_axis", {"type": mat_axes_type})
            for key, value in mat_axes_data.items():
                if isinstance(value, mapParam):
                    param = ET.SubElement(mat_axes, key, {"type": value.mtype})
                    param.text = value.mval
                else:
                    param = ET.SubElement(mat_axes, key)
                    param.text = str(value)

        # Check if a material with the same ID already exists
        mat_sec = self.tree.getroot().find("Material")
        if mat_sec is None:
            raise KeyError(f"<Material> tag not in FEB file: {self.ref_fname}!")

        existing_material = mat_sec.find(f"./material[@id='{mat_id}']")
        if existing_material is not None:
            print(f"Removing existing material <{mat_name}> at id: <{mat_id}>")
            mat_sec.remove(existing_material)

        print(f"Adding new material <{mat_name}> of type <{mat_type}")
        mat_sec.append(material)

        # sort material by id because FEBio
        mat_sec[:] = sorted(mat_sec, key=lambda x: int(x.attrib["id"]))

    def findPartSpecs(self, elem_set: str) -> tuple[str, np.ndarray]:
        """
        Find the elem/node ids for the given elem_set.

        : param str elem_set: target elem set
        : raises RuntimeError: elem_set not found in feb file
        : return tuple[str, np.ndarray]: data in {cell_type: cell_ids} format
        """
        num_parts = len(self.mesh.cell_data[PART_ID])  # find number of parts in mesh
        for part_idx in range(num_parts):  # iterate over
            part_cells = self.mesh.cells[part_idx]  # ... get part info
            part_descr = np.asarray(self.mesh.cell_data[PART_ID][part_idx])  # ... tags
            if all([pd == elem_set for pd in part_descr]):  # ... check match
                return part_cells.type, part_cells.data
        raise RuntimeError(f"Elem set {elem_set} not found")

    def addElemScalarMap(self, map_name: str, elem_set: str,
                         scalar_func: Callable | None = None,
                         scalar_data: np.ndarray | None = None):
        if scalar_func is None and scalar_data is None:
            self.logError("Either scalar_func or scalar_data must be provided!", "addElemScalarMap")

        self.addElemScalarData(id_tag="name", id_val=map_name,
                               elem_set=elem_set, scalar_func=scalar_func, scalar_data=scalar_data)

    def getElemCentroids(self, elem_set: str) -> np.ndarray:
        _, conn = self.findPartSpecs(elem_set=elem_set)
        nodes = self.mesh.points.copy()
        centroids = nodes[conn].mean(axis=1)
        return centroids

    def addElemScalarData(self,
                          id_tag: str,
                          id_val: str,
                          elem_set: str,
                          scalar_func: Callable | None = None,
                          scalar_data: np.ndarray | None = None):
        etype, conn = self.findPartSpecs(elem_set=elem_set)
        nodes = self.mesh.points.copy()
        if scalar_func is not None:
            centroids = nodes[conn].mean(axis=1)
            scalars = [scalar_func(c) for c in centroids]
            self.logInfo(f"Adding scalar field for {elem_set} using func.", "addElemScalarData")
        elif scalar_data is not None:
            assert len(scalar_data) == conn.shape[0], f"Bad scalar data for elset: {elem_set}"
            scalars = scalar_data
        else:
            raise RuntimeError("Either scalar function or the scalar data must be defined!")

        mesh_dat = self.tree.getroot().find("MeshData")
        if mesh_dat is None:  # no mesh data section
            mesh_dat = ET.SubElement(self.tree.getroot(), "MeshData")

        # Create the <ElementData> element
        elem_data = ET.SubElement(mesh_dat, "ElementData", {id_tag: id_val, "elem_set": elem_set})

        # Add <elem> elements with lid and scalar values
        for lid, scalar in enumerate(scalars, start=1):
            elem = ET.SubElement(elem_data, "elem", {"lid": str(lid)})
            elem.text = f"{scalar:.6g}"

        self.logInfo(
            f"Added scalar field for {elem_set} (type: {etype}, # {conn.shape[0]})", "addElemScalarData")

    def addElemMatAxes(self, elem_set: str, func: Callable | None = None, data: list[dict] | None = None):
        if func is None and data is None:
            self.logError("Either func or data must be provided!", "addElemMatAxes")

        self.addElemVectorData(id_tag="type", id_val="mat_axis",
                               elem_set=elem_set, func=func, data=data)

    def readMatAxes(self, elem_set: str) -> np.ndarray:
        mesh_dat = self.tree.getroot().find("MeshData")
        if mesh_dat is None:  # no mesh data section
            self.logError("No mesh data found in file!", "readMatAxes")

        elem_data = mesh_dat.find(f"./ElementData[@elem_set='{elem_set}'][@type='mat_axis']")
        if elem_data is None:
            self.logError(f"No element data found for elem_set: {elem_set}", "readMatAxes")

        vectors_a = list()
        vectors_d = list()
        elem_ids = list()
        for elem in elem_data.findall("e"):
            elem_ids.append(int(elem.attrib.get("lid", -1)))  # get the element id

            for vec_data in elem:
                key = vec_data.tag
                assert vec_data.text is not None, f"Missing vector data for key: {key} in elem_set: {elem_set}"
                data = [float(v) for v in vec_data.text.split(",")]
                if key == "a":
                    vectors_a.append(data)
                elif key == "d":
                    vectors_d.append(data)
                else:
                    self.logError(f"Unknown material axis vector key found: {key}", "readMatAxes")

        vectors = np.c_[np.array(elem_ids) - 1, np.array(vectors_a), np.array(vectors_d)]
        return vectors

    def replaceMatAxes(self, elem_set: str, data: list[dict]):
        """
        Replace mat axes with new data.

        Example of data:
        [
            {"lid": 1, "a": [1.0, 0.0, 0.0], "d": [0.0, 1.0, 0.0]},
            {"lid": 2, "a": [0.0, 1.0, 0.0], "d": [1.0, 0.0, 0.0]},
            ...
        ]

        :param str elem_set: target element set/part
        :param list[dict] data: mat axes data as list of dict, each dict should have keys 'lid', 'a', and 'd' for the element id, a vector, and d vector, respectively. Example:
        """
        mesh_dat = self.tree.getroot().find("MeshData")
        if mesh_dat is None:  # no mesh data section
            self.logError("No mesh data found in file!", "readMatAxes")

        elem_data = mesh_dat.find(f"./ElementData[@elem_set='{elem_set}'][@type='mat_axis']")
        if elem_data is None:
            self.logError(f"No element data found for elem_set: {elem_set}", "readMatAxes")

        mesh_dat.remove(elem_data)  # remove existing data for the elem_set
        # create new element data section
        elem_data = ET.SubElement(mesh_dat, "ElementData", {
                                  "type": "mat_axis", "elem_set": elem_set})
        for spec in data:
            lid = spec.get("lid", None)
            elem = ET.SubElement(elem_data, "e", {"lid": str(lid)})
            for key, value in spec.items():
                if key != "lid":
                    vec_data = ET.SubElement(elem, key)
                    vec_data.text = ",".join(map(str, value))

    def addElemVectorData(
        self, id_tag: str, id_val: str, elem_set: str, func: Callable | None = None, data: list[dict] | None = None
    ):
        """
        Add element vector data.

        Either func or data must be provided. If func is provided, it will be called with element centroids.
        The output must be a dictionary with key and value describing the vector data. Example:

        ```
        def mat_axes_func(xy):
            return {'a': [xy[0], 0.0, 0.0], 'b': [0.0, 1.0, xy[1]]}
        ```

        The function will be called for each element centroid and the returned dictionary will be used to populate the vector data.

        :param str id_tag: xml id tag
        :param str id_val: xml id value
        :param str elem_set: target element set
        :param Callable | None func: data generator func, defaults to None
        :param list[dict] | None data: raw data, defaults to None
        """
        etype, conn = self.findPartSpecs(elem_set=elem_set)
        nodes = self.mesh.points.copy()
        if func is not None:
            centroids = nodes[conn].mean(axis=1)
            vectors = [func(c) for c in centroids]
        elif data is not None:
            vectors = data
        else:
            self.logError("Either func or data must be provided!", "addElemVectorData")

        mesh_dat = self.tree.getroot().find("MeshData")
        if mesh_dat is None:  # no mesh data section
            mesh_dat = ET.SubElement(self.tree.getroot(), "MeshData")

        # Create the <ElementData> element
        # if exists, replace the existing one with the same id and elem_set
        existing_elem_data = mesh_dat.find(f"ElementData")
        for elem_data in mesh_dat.findall("ElementData"):
            if elem_data.attrib.get(id_tag) == id_val and elem_data.attrib.get("elem_set") == elem_set:
                existing_elem_data = elem_data
                break
        if existing_elem_data is not None:
            self.logInfo(
                f"Element data with {id_tag}={id_val} already exists for elem_set: {elem_set}, replacing it.",
                "addElemVectorData",
            )
            mesh_dat.remove(existing_elem_data)
        elem_data = ET.SubElement(mesh_dat, "ElementData", {id_tag: id_val, "elem_set": elem_set})

        # Add <elem> elements with lid and scalar values
        for lid, vec_dict in enumerate(vectors, start=1):
            elem = ET.SubElement(elem_data, "elem", {"lid": str(lid)})
            for key, vec in vec_dict.items():
                sub_elem = ET.SubElement(elem, key)
                sub_elem.text = ",".join(f"{v:.6g}" for v in vec)  # Format vector values

        self.logInfo(
            f"Added vector field for {elem_set} (type: {etype}, # {conn.shape[0]})", "addElemScalarData")

    def bc_adjustSurfaceForce(self, name: str, surf: str, load: np.ndarray):
        # sample code to update (targets <force> tag):
        # <surface_load name="force_x" surface="Force1" type="force">
        # 	<scale lc="1">1</scale>
        # 	<force>1001,0,0</force>
        # 	<shell_bottom>0</shell_bottom>
        # </surface_load>

        loads = self.tree.getroot().find("Loads")
        if loads is None:
            self.logError("Cant find <Loads> section", "bc_adjustSurfaceForce")

        for load_tag in loads.findall("surface_load"):
            if load_tag.attrib.get("name") == name and load_tag.attrib.get("surface") == surf:
                force_tag = load_tag.find("force")
                if force_tag is None:
                    raise RuntimeError(f"No <force> tag found under surface_load: {name}")
                force_val = ",".join([str(f) for f in load.flatten()])
                print("Found target surface_load, adjusting the force values to: ", force_val)
                force_tag.text = force_val
                return

    def bc_adjustNodalDisplacement(self, name: str, node_set: str, dof: str, value: float):
        # sample code to update (targets <bc> tag):
        # <bc name="DispX" node_set="@surface:PrescribedDisplacement4" type="prescribed displacement">
        # 	<dof>x</dof>
        # 	<value lc="1">1</value>
        # 	<relative>0</relative>
        # </bc>

        boundary = self.tree.getroot().find("Boundary")
        if boundary is None:
            self.logError("Cant find <Boundary> section", "bc_adjustNodalDisplacement")

        for bc in boundary.findall("bc"):
            if bc.attrib.get("name") == name and bc.attrib.get("node_set") == node_set and bc.attrib.get("type") == "prescribed displacement":
                dof_tag = bc.find("dof")
                if dof_tag is None:
                    raise RuntimeError(f"No <dof> tag found under bc: {name}")
                value_tag = bc.find("value")
                if value_tag is None:
                    raise RuntimeError(f"No <value> tag found under bc: {name}")

                assert dof in ("x", "y", "z"), f"Invalid dof: {dof}. Must be 'x', 'y', or 'z'."
                dof_tag.text = dof
                value_tag.text = str(value)
                print(f"Adjusting the displacement values to: {value} in dof {dof}")
                return

    def bc_adjustBoundaryF(self, name: str, F: np.ndarray):
        boundary = self.tree.getroot().find("Boundary")
        if boundary is None:
            self.logError("Cant find <Boundary> section", "adjustBoundaryF")
        for bc in boundary.findall("bc"):
            if bc.attrib.get("name") == name and bc.attrib.get("type") == "prescribed deformation":
                f_tag = bc.find("F")
                if f_tag is None:
                    raise RuntimeError(f"No F tag found under bc: {name}")
                f_val = ",".join([str(f) for f in F.flatten()])
                print("Found target bc, adjusting the F values to: ", f_val)
                f_tag.text = f_val
                return

    def adjustLoadCurvePts(self, id: str, lc_name: str, pts: np.ndarray):
        # example:
        # <LoadData>
        # <load_controller id="1" name="LC1" type="loadcurve">
        # 	<interpolate>LINEAR</interpolate>
        # 	<extend>CONSTANT</extend>
        # 	<points>
        # 	<pt>0.0000,0.0000</pt>
        # 	<pt>0.0010,0.0000</pt>
        load_root = self.tree.getroot().find("LoadData")
        if load_root is None:
            self.logError("Cant find <LoadData> section", "adjustLoadCurvePts")

        controllers = load_root.findall("load_controller")
        if controllers is None:
            self.logError("Cant find <load_controller> section", "adjustLoadCurvePts")

        for lc in controllers:
            if lc.attrib.get("name") == lc_name and lc.attrib.get("type") == "loadcurve" and lc.attrib.get("id") == str(id):
                points_tag = lc.find("points")
                if points_tag is None:
                    raise RuntimeError(f"No <points> tag found under load_controller: {lc_name}")
                # Clear existing points
                for pt in points_tag.findall("pt"):
                    points_tag.remove(pt)
                # Add new points
                for pt in pts:
                    pt_tag = ET.SubElement(points_tag, "pt")
                    pt_tag.text = f"{pt[0]:.6g},{pt[1]:.6g}"
                print(f"Adjusted load curve points for {lc_name}")
                return

    def addMeshDataScalar(self, name: str, data: np.ndarray, loc: str, part_id: str):
        mesh_dat = self.tree.getroot().find("MeshData")
        if mesh_dat is None:  # no mesh data section
            mesh_dat = ET.SubElement(self.tree.getroot(), "MeshData")

        # Create the <ElementData> element
        if loc == "NodalData":
            for elem_data in mesh_dat.findall("NodalData"):
                if elem_data.attrib.get("name") == name and elem_data.attrib.get("node_set") == part_id:
                    mesh_dat.remove(elem_data)
                    print("Removed existing NodalData with name:", name, "and node_set:", part_id)
                    break
            elem_data = ET.SubElement(mesh_dat, "NodalData", {"name": name, "node_set": part_id})
        elif loc == "ElementData":
            for elem_data in mesh_dat.findall("ElementData"):
                if elem_data.attrib.get("name") == name and elem_data.attrib.get("elem_set") == part_id:
                    mesh_dat.remove(elem_data)
                    print("Removed existing ElementData with name:", name, "and elem_set:", part_id)
                    break

            elem_data = ET.SubElement(mesh_dat, "ElementData", {"name": name, "elem_set": part_id})
        else:
            raise RuntimeError(f"Invalid location: {loc}. Must be 'ElementData' or 'NodalData'.")

        # Add <elem> elements with lid and scalar values
        for lid, scalar in enumerate(data, start=1):
            elem = ET.SubElement(elem_data, "elem", {"lid": str(lid)})
            elem.text = f"{scalar:.6g}"

        self.logInfo(f"Added scalar data {part_id} ({loc}, #{data.shape[0]})",
                     "addMeshDataScalar")

    def readMeshDataScalar(self, name: str, loc: str, part_id: str) -> np.ndarray | None:
        mesh_dat = self.tree.getroot().find("MeshData")
        if mesh_dat is None:
            self.logError("No <MeshData> section found", "readMeshDataScalar")

        if loc == "NodalData":
            elem_data = mesh_dat.find(f"./NodalData[@name='{name}'][@node_set='{part_id}']")
        elif loc == "ElementData":
            elem_data = mesh_dat.find(f"./ElementData[@name='{name}'][@elem_set='{part_id}']")
        else:
            raise RuntimeError(f"Invalid location: {loc}. Must be 'ElementData' or 'NodalData'.")

        if elem_data is None:
            return None  # No data found for the given name and part_id

        scalars = []
        for elem in elem_data.findall("elem"):
            assert elem.text is not None, f"Missing scalar value for lid: {elem.attrib.get('lid')}"
            scalars.append(float(elem.text))

        return np.array(scalars)

    def save_as(self, fname: str):
        fname = fname + ".feb" if not fname.endswith(".feb") else fname
        # Convert the tree to a string
        raw_str = ET.tostring(self.tree.getroot(), encoding="utf-8")
        pretty_xml = self.prettify_xml(raw_str)

        # Write the prettified XML to the file
        with open(fname, "w", encoding="utf-8") as f:
            f.write(pretty_xml)

        # Log the save operation
        self.logInfo(f"Saved XML tree to {fname}", "save_as")

    def exportToVTK(self, output_file: str, elem_type: list[str], cell_data: dict[str, np.ndarray] = dict(),
                    point_data: dict[str, np.ndarray] = dict()):
        """
        Exports the meshio.Mesh object to a VTK file, converting string - based cell_data
        to numeric IDs temporarily for compatibility.

        : param output_file: Path to the output VTK file.
        : param elem_type: Element type to be exported (e.g., ['quad', 'hex']).
        : param cell_data: Dictionary of cell data to be added to the mesh.
        : param point_data: Dictionary of point data to be added to the mesh.
        : type output_file: str
        """
        try:
            import meshio
        except:
            raise RuntimeError("Failed to import MeshIO library.")

        # Create a copy of the mesh to modify cell_data temporarily
        mesh = self.mesh.copy()

        eids = [i for i, block in enumerate(mesh.cells) if block.type in elem_type]
        # print([(block.type, len(block.data)) for block in mesh.cells])
        # print("total cells:", sum(len(block.data) for block in mesh.cells))

        if not len(eids):
            avail_etypes = {block.type for block in mesh.cells}
            raise RuntimeError(f"Elem {elem_type} not in the mesh. Choose from {avail_etypes}")

        mesh.cells = [mesh.cells[i] for i in eids]
        mesh.cell_data = {name: [values[i] for i in eids]
                          for name, values in mesh.cell_data.items()}

        for key, blocks in mesh.cell_data.items():
            # print("Key", key, blocks)
            converted_blocks = []
            for block in blocks:
                arr = np.asarray(block)
                if arr.dtype.kind in ("U", "S", "O"):
                    labels = arr.astype(str)
                    unique = np.unique(labels)
                    lut = {label: idx for idx, label in enumerate(unique)}
                    converted_blocks.append(np.fromiter((lut[val] for val in labels), dtype=int))
                else:
                    converted_blocks.append(arr)
            mesh.cell_data[key] = converted_blocks

        for key, value in cell_data.items():
            mesh.cell_data[key] = [value] if isinstance(value, np.ndarray) else list(value)

        for key, value in point_data.items():
            mesh.point_data[key] = [value] if isinstance(value, np.ndarray) else list(value)

        # Write the modified mesh to a VTK file
        meshio.write(output_file, mesh, file_format="vtk", binary=True)

        # Log the export operation
        self.logInfo(f"Mesh exported to {output_file}", "exportToVTK")

    def ptsToSurfaceO3D(self, mesh: trimesh.Trimesh, query_points: np.ndarray):
        try:
            import open3d as o3d
        except:
            raise RuntimeError("Failed to import Open3D library.")

        # Convert the trimesh mesh to an Open3D TriangleMesh
        o3d_mesh = o3d.geometry.TriangleMesh()
        o3d_mesh.vertices = o3d.utility.Vector3dVector(mesh.vertices)
        o3d_mesh.triangles = o3d.utility.Vector3iVector(mesh.faces)

        # Create a RaycastingScene and add the mesh
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(o3d_mesh))

        # Query the closest points
        query_points_tensor = o3d.core.Tensor(query_points, dtype=o3d.core.Dtype.Float32)
        results = scene.compute_closest_points(query_points_tensor)

        # Extract the closest points
        closest_points = results["points"].numpy()  # Exact closest points on the surface
        distances = np.linalg.norm(query_points - closest_points,
                                   axis=1)  # Distances to the surface
        return closest_points, distances

    def createSurface(self, surf_id: str) -> pv.PolyData:
        _, conn = self.findPartSpecs(surf_id)
        nids = np.unique(conn.flatten())
        nodes = self.mesh.points[nids, :]
        index_map = {old_idx: new_idx for new_idx, old_idx in enumerate(nids)}
        re_conn = np.vectorize(index_map.get)(conn)

        # Create PyVista PolyData
        if conn.shape[1] == 4:  # Quad connectivity
            faces = np.hstack([[4] + list(face) for face in re_conn])
        elif conn.shape[1] == 3:  # Triangle connectivity
            faces = np.hstack([[3] + list(face) for face in re_conn])
        else:
            raise ValueError("Unsupported connectivity format. Must be triangles or quads.")

        mesh = pv.PolyData(nodes, faces)

        if conn.shape[1] == 4:  # is quad
            mesh = mesh.triangulate()

        return mesh  # type: ignore

    def addLogVariable(self, loc: str, var_list: list[str], outfile: str,
                       replace: bool = True, extra_info: dict = dict()):
        """
        Instruct to write data in log file.

        :param str loc: data location, choose from "node_data", "element_data", or other FEBio log locations
        :param list[str] var_list: list of variables, use FEBio keywords, e.g., ux, uy...
        :param str outfile: output file
        :param bool replace: replace existing output at target location, defaults to True
        :param dict extra_info: extra attribute, e.g., {"surface": "InnerSurf"} for face_data, defaults to empty dict
        """
        print(f"Searching for <Output> in FEB file for log data at {loc}...")
        output = self.tree.getroot().find("Output")
        if output is None:
            self.logError("Cant find <Output> section", "addLogVariable")

        logs = output.findall("logfile")
        if logs is None:
            self.logError("Cant find <logfile> section", "addLogVariable")

        if replace:  # replace the log variable if the same loc already exists, otherwise add a new log variable
            for logf in logs:
                child = logf.find(loc)
                if child is not None:
                    child.set("data", ";".join(var_list))
                    child.set("file", outfile)
                    for key, value in extra_info.items():
                        child.set(key, value)
                    print(f"Replaced log variable @ {loc} with variables: {var_list}")
                    return
            else:
                print(f"No existing log variable found at {loc}, adding new log variable.")
        # append the data to logs
        else:
            logf = ET.SubElement(output, "logfile")
            child = ET.SubElement(logf, loc, {"data": ";".join(var_list), "file": outfile})
            for key, value in extra_info.items():
                child.set(key, value)
            print(f"Added log variable @ {loc} with variables: {var_list}")

    # %% mitral valve specific

    def parallalSurfMatAxes(
        self,
        ref_surf: str,
        target_surf: str,
        map_part: str,
        use_open3d: bool = True,
        cross_axis: list[float] = [0, 0, 1],
    ):
        """
        Create local(material) coordinate system such that one of the axis is in the direction of ref to target surface.

        The axes are created as follows:
        - `n := normal = surf_based` computed for an element as `P_target - P_ref` where `P_X` is the nearest point on `X` surface from the centroid of the element.
        - `t_approx := tangent = cross_axis` (from args, first approximation)
        The actual tangent direction at a point is compute as follows:
        For `n` and `t_approx`, one can compute `t = cross(n, t_approx)` which is normal to `n`. The `n` and `t` are then passed to FEBio as `a` and `d` vectors. The third dimension is calculated automatically by FEBio.

        : param str target_surf: target surface
        : param str ref_surf: ref surface
        : param str map_part: part for which coordinate system is created
        : param bool use_open3d: use open3d to compute vectors(faster), defaults to True
        : param list[float] cross_axis: cross axis used to create the coordiante system, defaults to[0, 0, 1]
        """
        ref_pvsurf = self.createSurface(ref_surf)
        target_pvsurf = self.createSurface(target_surf)
        ref_mesh = trimesh.Trimesh(
            vertices=target_pvsurf.points, faces=target_pvsurf.faces.reshape(-1, 4)[
                :, 1:], process=False
        )
        target_mesh = trimesh.Trimesh(
            vertices=ref_pvsurf.points, faces=ref_pvsurf.faces.reshape(-1, 4)[:, 1:], process=False
        )

        _, conn = self.findPartSpecs(elem_set=map_part)
        nodes = self.mesh.points
        centroids = nodes[conn].mean(axis=1)

        self.logInfo("Computing distance from centroids to surfaces...", "mitralValveInterp")
        if use_open3d:
            self.logInfo("Computing distance using Open3D", "mitralValveInterp")
            pts_ref, d_ref = self.ptsToSurfaceO3D(ref_mesh, centroids)
            pts_target, d_target = self.ptsToSurfaceO3D(target_mesh, centroids)
        else:
            self.logInfo("Computing distance using Trimesh (slower)", "mitralValveInterp")
            pts_ref, d_ref, _ = trimesh.proximity.closest_point(ref_mesh, centroids)
            pts_target, d_target, _ = trimesh.proximity.closest_point(target_mesh, centroids)

        # normal from the centroid to surfaces (in direction of ref to target)
        normals = pts_target - pts_ref
        # generate local coordinate sys, n: surf normal, t: tangent, z: n x t (auto in febio)
        n = normals / np.linalg.norm(normals, axis=1).reshape(-1, 1)
        self.logInfo(f"Creating local coord with cross axis: {cross_axis}", "mitralValveMatAxes")
        cax = np.tile(cross_axis, (n.shape[0], 1))
        t = np.cross(n, cax)
        axes_data = [{"a": n[i, :], "d": t[i, :]} for i in range(n.shape[0])]
        self.addElemMatAxes(map_part, data=axes_data)

    def parallelSurfInterp(
        self,
        ref_surf: str,
        target_surf: str,
        map_part: str,
        scalar_func: Callable | None = None,
        use_open3d: bool = True,
        export_vtk: bool = False,
    ) -> np.ndarray:
        """
        Create an interpolating distance map from reference surface(`ref_surf`) to target surface(`target_surf`).
        The distance is computed at the centroid of the elements in the part designated by `map_part`. The distance field
        is passed through `scalar_func` function if specified before returning.

        The distance field, `t` is calculated as `t = d_ref / (d_ref + d_target)` where `d_X` indicates distance of a point from `X` surface.

        The result is appropriate for parallel surfaces. For other cases, a vector - like / cosine based approach may be more meaningful.

        : param str ref_surf: reference surface(distance param, `t=0`)
        : param str target_surf: target surface(`t=1`)
        : param str map_part: name of the part for which the distance field is computed
        : param Callable | None scalar_func: optional function that operates on `t`, defaults to None (identity)
        : param bool use_open3d: use open3d to calculate the distance(faster), defaults to True
        : param bool export_vtk: export the results to a VTK file, defaults to False
        : return np.ndarray: param `t` or `scalar_func(t)`
        """
        target_pvsurf = self.createSurface(target_surf)
        ref_pvsurf = self.createSurface(ref_surf)
        target_surf_mesh = trimesh.Trimesh(
            vertices=target_pvsurf.points, faces=target_pvsurf.faces.reshape(-1, 4)[
                :, 1:], process=False
        )
        ref_surf_mesh = trimesh.Trimesh(
            vertices=ref_pvsurf.points, faces=ref_pvsurf.faces.reshape(-1, 4)[:, 1:], process=False
        )

        _, conn = self.findPartSpecs(elem_set=map_part)
        nodes = self.mesh.points
        centroids = nodes[conn].mean(axis=1)

        self.logInfo("Computing distance from centroids to surfaces...", "mitralValveInterp")
        if use_open3d:
            self.logInfo("Computing distance using Open3D", "mitralValveInterp")
            pts_target, d_target = self.ptsToSurfaceO3D(target_surf_mesh, centroids)
            pts_ref, d_ref = self.ptsToSurfaceO3D(ref_surf_mesh, centroids)
        else:
            self.logInfo("Computing distance using Trimesh (slower)", "mitralValveInterp")
            pts_target, d_target, _ = trimesh.proximity.closest_point(target_surf_mesh, centroids)
            pts_ref, d_ref, _ = trimesh.proximity.closest_point(ref_surf_mesh, centroids)

        param_t = d_ref / (d_target + d_ref)

        self.logInfo("... distance parameter computed", "mitralValveInterp")

        # Create PyVista PolyData for centroids
        if export_vtk:
            pv_points = pv.PolyData(centroids)
            pv_points["Param_t"] = param_t  # Add scalar data for visualization
            pv_points["Distance_target"] = d_target
            pv_points["Distance_ref"] = d_ref
            pv_points.save(self.ref_fname.replace(".feb", "_centroid.vtk"))
            self.logInfo("Exported centroid data to VTK", "mitralValveInterp")

        if scalar_func is not None:
            return scalar_func(param_t)
        else:
            return param_t


def testScalar(r: np.ndarray) -> float:
    x = r[0]
    y = r[1]
    z = r[2]
    return abs(np.sin(x) * np.cos(y) * (z + 1) ** 2) + 1


def testDepth(t: np.ndarray) -> np.ndarray:
    return np.sin(t * 2 * np.pi)


def testDepthSeg(t: np.ndarray) -> np.ndarray:
    out = np.zeros(t.shape)
    out[np.flatnonzero(t < 0.5)] = 0.5 * t[np.flatnonzero(t < 0.5)]
    out[np.flatnonzero(t >= 0.5)] = np.exp(-t[np.flatnonzero(t >= 0.5)])
    return out


def testMatAxis(r: np.ndarray) -> dict:
    a = np.array([r[0], r[1] / 2, r[2]])  # Shape: (3, nx, ny, nz)
    b = np.array([r[0], r[1] / 4, r[2] / 2])  # Shape: (3, nx, ny, nz)

    return {"a": a / np.linalg.norm(a), "d": b / np.linalg.norm(b)}


class DepthFunction:
    def __init__(self) -> None:
        rdat = pd.read_csv("./rausch_data.csv")
        x = rdat["depth"].to_numpy() / 100  # convert to fraction
        k_anterior = rdat["k_ant"].to_numpy() / 100  # convert to fraction
        mu_anterior = rdat["mu_ant"].to_numpy() - 90  # convert to angle about tangent
        self.interp_ant_kappa = UnivariateSpline(x, k_anterior, s=1)
        self.interp_ant_mu = UnivariateSpline(x, mu_anterior)

    def anterior_kappa(self, t: np.ndarray) -> np.ndarray:
        return np.asarray(self.interp_ant_kappa(t))

    def anterior_mu(self, t: np.ndarray) -> np.ndarray:
        return np.asarray(self.interp_ant_mu(t))


if __name__ == "__main__":
    df = DepthFunction()
    fw = FEBwriter("./jobs/biax.feb")
    fw.readMesh(surf_type="quad4")
    field = fw.parallelSurfInterp(
        target_surf="inner", ref_surf="outer", map_part="Part1", scalar_func=df.anterior_kappa
    )
    fw.addElemScalarMap("map_C1", "Part1", scalar_data=field)

    fw.parallalSurfMatAxes(target_surf="inner", ref_surf="outer",
                           map_part="Part1", cross_axis=[1, 0, 0])

    field = fw.parallelSurfInterp(target_surf="inner", ref_surf="outer",
                                  map_part="Part1", scalar_func=df.anterior_mu)
    fw.addElemScalarMap("map_phi", "Part1", scalar_data=field)

    fw.addMaterial(
        mat_id="1",
        mat_name="Material1",
        mat_type="coupled trans-iso Mooney-Rivlin",
        params={"c1": mapParam("map", "map_C1"), "c2": 1, "c3": 1,
                "c4": 1, "c5": 1, "lam_max": 1, "k": 1},
        fiber_type="angles",
        fiber_params={"theta": mapParam("map", "map_phi"), "phi": mapParam("map", "map_phi")},
        mat_axes_type="angles",
        mat_axes_data={"theta": 90, "phi": 0},
    )

    fw.save_as("./jobs/biax_mapped.feb")
