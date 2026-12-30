# Module to run FDTD simulations with Tidy3D

# Import packages
import os
import numpy as np
import h5py
import networkx as nx
import glob
import tidy3d as td
import tidy3d.web as web
from scipy.interpolate import interp1d



def get_sim_box_size(supercell_edge_length, target_orientation=(1,0,0)):
    """Based on the supercell edge length and the target orientation, return
    the simulation box size such that periodic boundary conditions are
    fulfilled"""
    
    if target_orientation == (1,0,0):
        sim_box_size = (supercell_edge_length, 
                        supercell_edge_length,
                        supercell_edge_length)
        
    elif target_orientation == (1,1,0):
        sim_box_size = (supercell_edge_length,
                        np.sqrt(2)*supercell_edge_length,
                        np.sqrt(2)*supercell_edge_length)
        
    elif target_orientation == (1,1,1):
        sim_box_size = (np.sqrt(6)*supercell_edge_length, 
                        np.sqrt(2)*supercell_edge_length,
                        np.sqrt(3)*supercell_edge_length)
    
    return sim_box_size


def is_inside_sim_box(transformed_geometry, sim_box_size):
    """Check if the transformed geometry is inside the simulation box."""
    
    min_coords, max_coords = transformed_geometry.bounds

    # convert to NumPy arrays
    min_coords = np.asarray(min_coords, dtype=float)
    max_coords = np.asarray(max_coords, dtype=float)
    
    # smallest absolute value in each dimension
    min_abs = np.minimum(np.abs(min_coords), np.abs(max_coords))

    # test against half the box length
    condition = min_abs < (sim_box_size / 2)

    return np.all(condition)


def transform_geometry(geometry,
                    target_orientation=(1,0,0),
                    propagation_direction="z",
                    supercell_edge_length=6.9282032302755105,
                    sim_box_size=None):
    """Given a geometry in a supercell with (100) orientation, transform it to 
    a target orientation
    """

    if sim_box_size is None:
        sim_box_size = get_sim_box_size(supercell_edge_length, 
                                        target_orientation)

    sim_box_size = np.asarray(sim_box_size, dtype=float)
    sim_box_size[2] = supercell_edge_length

    transformed_geometries = []

    if target_orientation == (1, 0, 0):
        if propagation_direction == "x":
            transformed_geometries = [geometry.rotated(np.pi / 2, axis=1)]
        elif propagation_direction == "y":
            transformed_geometries = [geometry.rotated(-np.pi / 2, axis=0)]
        elif propagation_direction == "z":
            transformed_geometries = [geometry]
        else:
            raise Exception("The given propagation direction is not implemented.")

    elif target_orientation == (1, 1, 0):

        for y_shift in [-1, 1]:
            for z_shift in [-1, 1]:

                transformed_geometry = (
                    geometry.translated(0, 
                                        y_shift * supercell_edge_length / 2,
                                        z_shift * supercell_edge_length / 2)
                    .rotated(np.pi / 4, axis=0))

                if is_inside_sim_box(transformed_geometry, sim_box_size):
                    transformed_geometries.append(transformed_geometry)

    elif target_orientation == (1, 1, 1):

        for x_shift in [-1, 0, 1]:
            for y_shift in [-1, 0, 1]:
                for z_shift in [-1, 0, 1]:

                    transformed_geometry = (
                        geometry.translated(x_shift * supercell_edge_length,
                                            y_shift * supercell_edge_length,
                                            z_shift * supercell_edge_length)
                        .rotated(np.pi / 4, axis=0)
                        .rotated(np.arctan(-1/np.sqrt(2)), axis=1)
                    )

                    if is_inside_sim_box(transformed_geometry, sim_box_size):
                        transformed_geometries.append(transformed_geometry)

    else:
        raise Exception("The given target orientation is not implemented.")

    return transformed_geometries


def get_structure_from_network_for_sim(network_for_sim_path, 
    refr_index_medium=1.5,
    conductivity_medium=0.0,
    bond_radius=0.35,
    supercell_edge_length=6.9282032302755105,
    bond_length_micron=1.0,
    slab_width=None,
    target_orientation=(1,0,0),
    propagation_direction="z",
    sim_box_size=None):
    """Load a network for simulation from an gml file and return a Tidy3D
    structure object.
    """

    if slab_width is None:
        slab_width = supercell_edge_length

    if sim_box_size is None:
        sim_box_size = get_sim_box_size(slab_width, 
                                        target_orientation)

    graph = nx.read_gml(network_for_sim_path+".gml", destringizer=int)
    geometries = []
    
    # Loop through the vertices and create spheres
    for vertex in graph.nodes():

        position = graph.nodes[vertex]["position"]

        recentered_position = (
            position["x"] * bond_length_micron - supercell_edge_length/2, 
            position["y"] * bond_length_micron - supercell_edge_length/2, 
            position["z"] * bond_length_micron - supercell_edge_length/2)

        # Only process further, if all coordinates of the recentered position 
        # are smaller than half the slab width
        if not all(-slab_width/2 <= coord < slab_width/2 for coord 
                   in recentered_position):
            continue

        # Create a sphere at the given position
        sphere = td.Sphere(
            center=recentered_position,
            radius=bond_radius)
        # Transform the sphere to the target orientation
        oriented_spheres = transform_geometry(
            sphere, 
            target_orientation=target_orientation,
            propagation_direction=propagation_direction,
            supercell_edge_length=supercell_edge_length,
            sim_box_size=sim_box_size)

        geometries.extend(oriented_spheres)

    # Loop through the bonds and create cylinders
    for bond in graph.edges():

        bond_length = (np.sqrt(graph.edges[bond]["distance_squared"]) 
                       * bond_length_micron)
        
        position_1 = graph.nodes[bond[0]]["position"]
        position_2 = graph.nodes[bond[1]]["position"]

        center_position = (
            ((position_1["x"] + position_2["x"]) * bond_length_micron
             - supercell_edge_length) / 2,
            ((position_1["y"] + position_2["y"]) * bond_length_micron
             - supercell_edge_length) / 2,
            ((position_1["z"] + position_2["z"]) * bond_length_micron
             - supercell_edge_length) / 2)

        # Only process further if at least a part of the cylinder sits within
        # the box of edge length slab_width
        if not all(-slab_width/2-bond_length 
                   <= coord < slab_width/2+bond_length 
                   for coord in center_position):
            continue
        
        # Define cylinder oriented along the z axis
        cylinder_z_axis = td.Cylinder(center=(0,0,0),
                                      axis=2,
                                      length=bond_length,
                                      radius=bond_radius)
        # Spherical coordinates of the bond axis as r, theta, and phi
        bond_axis_spherical = td.Geometry.car_2_sph(
            graph.edges[bond]["vector"]["x"] * bond_length_micron,
            graph.edges[bond]["vector"]["y"] * bond_length_micron,
            graph.edges[bond]["vector"]["z"] * bond_length_micron)
        # Rotate first about the y and then about the z axis to obtain the
        # correct orientation of the cylinder
        cylinder = ((cylinder_z_axis.rotated(bond_axis_spherical[1], 1)
                     ).rotated(bond_axis_spherical[2], 2)
                    ).translated(center_position[0], 
                                 center_position[1],
                                 center_position[2])
        
        oriented_cylinders = transform_geometry(
            cylinder, 
            target_orientation=target_orientation,
            propagation_direction=propagation_direction,
            supercell_edge_length=supercell_edge_length,
            sim_box_size=sim_box_size)

        geometries.extend(oriented_cylinders)

    medium = td.Medium(permittivity=refr_index_medium**2, 
                       conductivity=conductivity_medium)
    structure = td.Structure(geometry=td.GeometryGroup(geometries=geometries), 
                             medium=medium)

    return structure


def get_pol_angle(polarization):
    """Return the polarization angle of the (first) source. """

    if polarization in ("Ex", "rc", "lc"):
        return 0
    elif polarization == "Ey":
        return np.pi/2
    raise ValueError(f"The polarization {polarization!r} is not implemented. "
                     "Use 'Ex', 'Ey', 'rc' or 'lc'.")


def get_planewave_source(freq0,
                         relative_freqw_planewave,
                         slab_thickness,
                         spacing,
                         inclination_angle=0,
                         polarization="Ex",
                         source_spatial_width=None):
    """Create a plane wave source with a given frequency and bandwidth. """

    if source_spatial_width is None:
        source_spatial_width = td.inf
    
    fwidth = relative_freqw_planewave * freq0
    pulse = td.GaussianPulse(
            freq0=freq0,
            fwidth=fwidth
        )

    source = td.PlaneWave(
        source_time = pulse,
        size=(source_spatial_width, source_spatial_width, 0),
        center=(0, 0, - slab_thickness/2 - 0.7*spacing),
        direction='+',
        pol_angle=get_pol_angle(polarization),
        angle_theta = inclination_angle/180*np.pi,  # Convert to radians
        name='planewave',
    )

    sources = [source]

    if polarization == "rc" or polarization == "lc":
        if polarization == "rc":
            phase = np.pi/2
        else:
            phase = -np.pi/2

        source_y = td.PlaneWave(
            source_time=pulse.copy(update={"phase": phase}),
            size=(source_spatial_width, source_spatial_width, 0),
            center=(0, 0, -slab_thickness/2 - 0.7*spacing),
            direction='+',
            pol_angle=np.pi/2, # Orthogonal to the first source
            angle_theta=inclination_angle/180*np.pi,
            name='planewave_y',
        )
        sources.append(source_y)

    return sources


def get_monitors_r_t(freq_range,
                              slab_thickness,
                              spacing,
                              nr_monitored_freqs=301,
                              monitor_spatial_width=None
                              ):
    """Create two monitors for the transmission and reflection of a slab. """

    if monitor_spatial_width is None:
        monitor_spatial_width = td.inf

    # frequencies and wavelengths of monitor
    monitor_freqs = np.linspace(freq_range[0], freq_range[1], 
                                nr_monitored_freqs)

    # We are interested in the reflected and the transmitted flux
    monitor_r = td.FluxMonitor(
        center = (0, 0, - slab_thickness/2 - 0.9*spacing),
        size = (monitor_spatial_width, monitor_spatial_width, 0),
        freqs = monitor_freqs,
        name='reflection_monitor',
    )

    monitor_t = td.FluxMonitor(
        center = (0, 0, slab_thickness/2 + 0.9*spacing),
        size = (monitor_spatial_width, monitor_spatial_width, 0),
        freqs = monitor_freqs,
        name='transmission_monitor',
    )

    return [monitor_r, monitor_t]


def get_field_monitors(freq_range,
                       slab_thickness,
                       smallest_wavelength,
                       spacing,
                       nr_monitored_freqs=301,
                       monitor_spatial_width=None
                       ):
    """Create four monitors measuring the transmitted and reflected fields,
    both in the near-field and far-field. """

    # frequencies and wavelengths of monitor
    monitor_freqs = np.linspace(freq_range[0], freq_range[1], 
                                nr_monitored_freqs)

    # We are interested in the reflected and the transmitted fields
    monitor_r_nf = td.FieldMonitor(
        center=(0, 0, - slab_thickness/2 - 0.5*smallest_wavelength),
        size=(monitor_spatial_width, monitor_spatial_width, 0),
        freqs=monitor_freqs,
        name="refl_nf_monitor",
        fields=["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"],
    )
    monitor_r_ff = td.FieldMonitor(
        center=(0, 0, - slab_thickness/2 - 0.9*spacing),
        size=(monitor_spatial_width, monitor_spatial_width, 0),
        freqs=monitor_freqs,
        name="refl_ff_monitor",
        fields=["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"],
    )

    monitor_f_center = td.FieldMonitor(
        center=(0, 0, 0),
        size=(monitor_spatial_width, monitor_spatial_width, 0),
        freqs=monitor_freqs,
        name="f_center_monitor",
        fields=["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"],
    )

    monitor_t_nf = td.FieldMonitor(
        center = (0, 0, slab_thickness/2 + 0.5*smallest_wavelength),
        size=(monitor_spatial_width, monitor_spatial_width, 0),
        freqs=monitor_freqs,
        name="trans_nf_monitor",
        fields=["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"],
    )

    monitor_t_ff = td.FieldMonitor(
        center = (0, 0, slab_thickness/2 + 0.9*spacing),
        size=(monitor_spatial_width, monitor_spatial_width, 0),
        freqs=monitor_freqs,
        name="trans_ff_monitor",
        fields=["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"],
    )

    return [monitor_r_nf, monitor_r_ff, monitor_f_center, monitor_t_nf, 
            monitor_t_ff]


def get_volume_field_monitor(freqs_nat_units,
                             slab_thickness,
                             interval=2,
                             margin_incident=0.3,
                             margin_transmitted=0.1):
    """Create a 3D monitor that records the complex electric near field (Ex, 
    Ey, Ez) in the whole slab at the given frequencies in natural units.

    Laterally, the monitor covers the whole simulation box. Along z, it covers 
    the slab plus a margin on the side of the source and on the transmission 
    side. Only every interval-th grid point is stored along each axis."""

    z_min = - slab_thickness/2 - margin_incident
    z_max = slab_thickness/2 + margin_transmitted

    return td.FieldMonitor(
        center=(0, 0, (z_min + z_max)/2),
        size=(td.inf, td.inf, z_max - z_min),
        freqs=[freq * td.C_0 for freq in freqs_nat_units],
        interval_space=(interval, interval, interval),
        name="volume_field_monitor",
        fields=["Ex", "Ey", "Ez"],
    )


def get_nr_dipoles_per_dim(freq0_nat_units,
                                  refr_index_medium=1.5,
                                  relative_freq_range=0.4,
                                  supercell_edge_length=6.9282032302755105,
                                  bond_length_micron=1.0):
    """Determine the number of random field entries along each dimension by
    by requiring that the shortest wavelength is represented by two field
    points and adding some buffer. """

    max_freq_nat_units = ((1 + relative_freq_range)
                                    *refr_index_medium*freq0_nat_units)
    min_wavelength = bond_length_micron / max_freq_nat_units
    # The factor of sqrt(3) is required to ensure that the shortest
    # wavelength is represented by at least two field points even if the wave
    # is not aligned with the grid
    nr_dipoles_per_dim = int(np.ceil(
        np.sqrt(3)*2*supercell_edge_length
        /min_wavelength
        ))+2
    return nr_dipoles_per_dim


def check_time_step_grid_point_limit(sim, 
                                     max_time_steps=50000, 
                                     max_grid_points=1e8):
    """Check if the number of time steps and grid points of a simulation
    exceed the maximum allowed values. """

    print("Number of time steps: ", sim.num_time_steps)
    print("Number of grid points: ", sim.num_cells)
    if sim.num_time_steps > max_time_steps:
        print("Simulation exceeds maximum number of time steps.")
    if sim.num_cells > max_grid_points:
        print("Simulation exceeds maximum number of grid points.")
    return


def get_sim_network_r_t(network_for_sim_path,
                            refr_index_medium=1.5,
                            conductivity_medium=0.0,
                            bond_radius=0.35,
                            runtime_f_min=105.0,
                            freq0_nat_units=0.25,
                            relative_freq_range=0.4,
                            relative_freqw_planewave=0.3,
                            supercell_edge_length=6.9282032302755105,
                            slab_width=None,
                            slab_thickness=None,
                            source_spatial_width=None,
                            monitor_spatial_width=None,
                            buffer_width=0.0,
                            target_orientation=(1,0,0),
                            propagation_direction="z",
                            polarization="Ex",
                            yee_grid_spacing = 1/3,
                            adaptive_grid=True,
                            nr_monitored_freqs=201,
                            pbc=True,
                            field_monitors=False,
                            volume_field_monitor=False,
                            volume_field_freqs_nat_units=None,
                            volume_field_interval=2,
                            refine_network_grid=False,
                            ):
    """Create a FDTD simulation with an incoming gaussian pulse and measure
    reflection and transmission.

    volume_field_monitor: if True, also record Ex, Ey and Ez in the whole slab
        (3D) at the frequencies volume_field_freqs_nat_units (list, in the same
        units as freq0_nat_units; default: only freq0_nat_units).
        volume_field_interval is the spatial down-sampling in grid cells. The 
        normalization simulation does not contain this monitor.
    refine_network_grid: if True, the adaptive grid resolves the wavelength 
        inside the network. If False, it only resolves the vacuum wavelength
        (cheaper, but less accurate).
    """

    if slab_width is None:
        slab_width = supercell_edge_length
    if slab_thickness is None:
        slab_thickness = supercell_edge_length
    if source_spatial_width is None:
        source_spatial_width = td.inf
    if monitor_spatial_width is None:
        monitor_spatial_width = td.inf

    freq0 = freq0_nat_units * td.C_0
    freq_range = np.array([(1-relative_freq_range)*freq0, 
                           (1+relative_freq_range)*freq0])
    lambda_range = (td.constants.C_0 / freq_range[1], 
                    td.constants.C_0 / freq_range[0])
    spacing = lambda_range[-1]

    if volume_field_monitor:
        if volume_field_freqs_nat_units is None:
            volume_field_freqs_nat_units = [freq0_nat_units]
        volume_field_freqs_nat_units = np.atleast_1d(
            volume_field_freqs_nat_units)
        min_freq, max_freq = freq_range / td.C_0
        # Allow for rounding at the edges of the band
        if (np.any(volume_field_freqs_nat_units < min_freq*(1-1e-9)) 
            or np.any(volume_field_freqs_nat_units > max_freq*(1+1e-9))):
            raise ValueError(
                "volume_field_freqs_nat_units must lie between "
                f"{min_freq:.4g} and {max_freq:.4g}.")

    # Convert time to FDTD units
    run_time = runtime_f_min / freq_range[0]

    sim_box_size = get_sim_box_size(slab_width, target_orientation)

    # With periodic boundaries, the lateral size must be a period of the 
    # rotated network, which is not slab_width for (110) and (111)
    if pbc:
        lateral_size = sim_box_size[:2]
    else:
        lateral_size = (slab_width, slab_width)
    
    structure = get_structure_from_network_for_sim(
        network_for_sim_path, 
        refr_index_medium=refr_index_medium,
        conductivity_medium=conductivity_medium,
        bond_radius=bond_radius,
        supercell_edge_length=supercell_edge_length,
        slab_width=slab_width,
        target_orientation=target_orientation,
        propagation_direction=propagation_direction,
        sim_box_size=sim_box_size)

    # Create two boxes with refractive index 1 that will overwrite the network
    # to create a flat termination and to use the same slab thickness for all
    # samples
    box_1 = td.Box(center=(0, 0, -(slab_thickness+spacing+1)/2), 
                   size=(td.inf, td.inf, spacing+1))
    box_2 = td.Box(center=(0, 0, (slab_thickness+spacing+1)/2), 
                   size=(td.inf, td.inf, spacing+1))
    
    box_medium = td.Medium(permittivity=1)

    boxes = [box_1, box_2]
    
    if buffer_width != 0.0:
        # Create four more boxes as a buffer between the sample and the 
        # simulation box edges
        box_3 = td.Box(center=((lateral_size[0]+buffer_width+1)/2, 0, 0), 
                       size=(buffer_width+1, td.inf, td.inf))
        box_4 = td.Box(center=(-(lateral_size[0]+buffer_width+1)/2, 0, 0), 
                       size=(buffer_width+1, td.inf, td.inf))
        box_5 = td.Box(center=(0, (lateral_size[1]+buffer_width+1)/2, 0),
                       size=(td.inf, buffer_width+1, td.inf))
        box_6 = td.Box(center=(0, -(lateral_size[1]+buffer_width+1)/2, 0),
                       size=(td.inf, buffer_width+1, td.inf))
        boxes.extend([box_3, box_4, box_5, box_6])

    if refine_network_grid:
        # Every box must be its own structure: the automatic mesher uses the
        # bounding box of a structure. The bounding box of two grouped boxes on
        # opposite sides covers the network, which is then meshed as vacuum.
        box_structures = [td.Structure(geometry=box, medium=box_medium) 
                          for box in boxes]
    else:
        box_structures = [
            td.Structure(geometry=td.GeometryGroup(geometries=boxes[i:i+2]), 
                         medium=box_medium)
            for i in range(0, len(boxes), 2)]

    structures = [structure] + box_structures

    sources = get_planewave_source(freq0,
                         relative_freqw_planewave,
                         slab_thickness,
                         spacing,
                         inclination_angle=0,
                         polarization=polarization,
                         source_spatial_width=source_spatial_width)
    
    monitors = get_monitors_r_t(freq_range=freq_range,
        slab_thickness=slab_thickness,
        spacing=spacing,
        nr_monitored_freqs=nr_monitored_freqs,
        monitor_spatial_width=monitor_spatial_width)

    if field_monitors:
        monitors.extend(get_field_monitors(freq_range=freq_range,
            slab_thickness=slab_thickness,
            smallest_wavelength=lambda_range[0],
            spacing=spacing,
            nr_monitored_freqs=nr_monitored_freqs,
            monitor_spatial_width=monitor_spatial_width))

    # The volume monitor is only added to the simulation with the network
    monitors_sim = list(monitors)
    if volume_field_monitor:
        monitors_sim.append(get_volume_field_monitor(
            freqs_nat_units=volume_field_freqs_nat_units,
            slab_thickness=slab_thickness,
            interval=volume_field_interval))
    
    # Apply the given boundary conditions
    if pbc:
        boundary_spec = td.BoundarySpec(
            x=td.Boundary.periodic(),
            y=td.Boundary.periodic(),
            z=td.Boundary(plus=td.Absorber(),minus=td.Absorber()),
        )
    else:
        boundary_spec = td.BoundarySpec.all_sides(boundary=td.Absorber())

    # Create adaptive or uniform grid according to the user's choice
    if adaptive_grid:
        grid_spec = td.GridSpec.auto(min_steps_per_wvl=20)
    else:
        # For a uniform grid, choose same lattice spacing as for the dipoles
        nr_source_points_per_dim = get_nr_dipoles_per_dim(
        freq0_nat_units,
        refr_index_medium=refr_index_medium,
        relative_freq_range=relative_freq_range,
        supercell_edge_length=slab_thickness)
        yee_grid_size = slab_thickness*yee_grid_spacing / (
            nr_source_points_per_dim)
        grid_spec = td.GridSpec.uniform(dl=yee_grid_size)
    
    sim = td.Simulation(size=(lateral_size[0]+2*buffer_width, 
                               lateral_size[1]+2*buffer_width, 
                               slab_thickness + 2*spacing),
                        grid_spec=grid_spec,
                        structures=structures,
                        sources=sources,
                        monitors=monitors_sim,
                        run_time=run_time,
                        boundary_spec=boundary_spec,
                        normalize_index=None,)

    # Check that simulation does not exceed maximum run time and grid points
    check_time_step_grid_point_limit(sim)

    # Create a second normalization simulation
    sim_normalize = sim.copy(update={'structures':[],
                                     'monitors':monitors})
    
    return [sim, sim_normalize]



def run_multiple_sims(sim_dict, save_path, batch_name="batch"):
    """Run a list of simulations. """
    sim_batch = web.run_async(sim_dict, path_dir=save_path+batch_name, 
                                  verbose=True)
    for task_name, task_id in sim_batch.task_ids.items():
        real_cost = web.real_cost(task_id)
        print("Real cost of task " + task_name + ":" , real_cost)
    return sim_batch



def download_batch(sim_batch, save_path):
    """Download the results of a batch returned by run_multiple_sims to
    save_path/<task name>.hdf5. """
    for task_name, task_id in sim_batch.task_ids.items():
        path = os.path.join(save_path, task_name + ".hdf5")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        web.download(task_id, path=path)



def load_sim_from_file(filepath, task_name):
    """Load a simulation from a file. """
    sim_data = td.SimulationData.from_file(fname=filepath+task_name+".hdf5")
    return sim_data



def save_r_t_from_sim_data(sim_data, 
                           sim_data_normalize,
                           save_path,
                           filename="some_network",
                           field_monitors=False):
    """Save the normalized transmission and reflection data from a simulation
    to an h5 file."""

    # Get the transmission and reflection data
    transmission = sim_data['transmission_monitor'].flux
    reflection = -sim_data['reflection_monitor'].flux

    # Get the normalization data
    transmission_normalize = sim_data_normalize['transmission_monitor'].flux
    freqs = (np.array(sim_data_normalize['transmission_monitor'].monitor.freqs)
               / td.constants.C_0)
    
    # Normalize the transmission and reflection data
    transmission /= transmission_normalize
    reflection /= transmission_normalize

    # Create a dictionary to save the data
    data_dict = {
        'transmission': transmission,
        'reflection': reflection,
        'freqs': freqs
    }

    if field_monitors:
        monitors = ['refl_nf', 
                    'refl_ff', 
                    'f_center',
                    'trans_nf',
                    'trans_ff']

        for monitor in monitors:
            monitor_data = sim_data[monitor+"_monitor"]
            field = np.concatenate((np.array(monitor_data.Ex)/np.sqrt(np.array(transmission_normalize)), 
                                    np.array(monitor_data.Ey)/np.sqrt(np.array(transmission_normalize)), 
                                    np.array(monitor_data.Ez)/np.sqrt(np.array(transmission_normalize)), 
                                    np.array(monitor_data.Hx)/np.sqrt(np.array(transmission_normalize)), 
                                    np.array(monitor_data.Hy)/np.sqrt(np.array(transmission_normalize)), 
                                    np.array(monitor_data.Hz)/np.sqrt(np.array(transmission_normalize))), axis=2)

            data_dict[monitor] = field

        filename_addition = "_r_t_fields.hdf5"
    else:
        filename_addition = "_r_t_only.hdf5"

    # Save the data to an h5 file
    with h5py.File(save_path+filename+filename_addition, 'w') as f:
        for key, value in data_dict.items():
            f.create_dataset(key, data=value)

    return data_dict



def save_volume_field_from_sim_data(sim_data, 
                                    sim_data_normalize,
                                    save_path,
                                    filename="some_network"):
    """Save the 3D electric field recorded with volume_field_monitor=True to an
    h5 file.

    The datasets Ex, Ey and Ez are complex with the axes (x, y, z, frequency).
    They are divided by the amplitude of the incident plane wave, so that
    |Ex|^2 + |Ey|^2 + |Ez|^2 is the intensity enhancement |E|^2/|E_0|^2. The 
    phase is only defined up to a constant for each frequency. The coordinates
    x, y, z are in micrometers and freqs is in the same units as 
    freq0_nat_units. """

    sim = sim_data.simulation
    source = sim.sources[0]

    field_data = sim_data["volume_field_monitor"]
    field_freqs = np.array(field_data.monitor.freqs)

    # Incident power at the frequencies of the field monitor. The spectrum of
    # the source is a Gaussian, so its logarithm is interpolated. 
    flux = sim_data_normalize["transmission_monitor"].flux
    freqs = np.array(flux.f)
    power = np.array(flux)
    valid = power > 0
    log_power = interp1d(freqs[valid] / td.C_0, np.log(power[valid]), 
                         kind="cubic", fill_value="extrapolate")
    incident_power = np.exp(log_power(field_freqs / td.C_0))

    # Amplitude of the plane wave in vacuum: P = |E_0|^2 / (2 eta_0) * area
    area = (min(source.size[0], sim.size[0]) 
            * min(source.size[1], sim.size[1]))
    incident_amplitude = np.sqrt(2 * td.ETA_0 * incident_power / area)

    data_dict = {
        component: (np.array(getattr(field_data, component)) 
                    / incident_amplitude).astype(np.complex64)
        for component in ["Ex", "Ey", "Ez"]}
    data_dict.update(
        x=np.array(field_data.Ex.x),
        y=np.array(field_data.Ex.y),
        z=np.array(field_data.Ex.z),
        freqs=field_freqs / td.C_0)

    with h5py.File(save_path+filename+"_volume_field.hdf5", 'w') as f:
        for key, value in data_dict.items():
            f.create_dataset(key, data=value)

    return data_dict
