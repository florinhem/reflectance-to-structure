import pandas as pd
import h5py
import numpy as np
import tidy3d as td
import matplotlib.pyplot as plt
from matplotlib import colors
import re
import os
from uncertainties import unumpy
import cycler
import colour
from scipy.interpolate import interp1d
import matplotlib.colors as mcolors
from matplotlib.ticker import ScalarFormatter

def get_run_and_filenames_vec_without_test(filenames_vec, run_max):
    pattern = re.compile(r'run_(\d+)/')
    run_and_filenames_vec_without_test = [
        f for f in filenames_vec 
        if (match := pattern.search(f)) and 1 <= int(match.group(1)) <= run_max
    ]
    return run_and_filenames_vec_without_test


def get_order_metrics_dict(order_metric_path, nr_networks_per_avg):

    # load the order metric data
    # the order metric data is a dictionary, save it to a variable called order_metric_dict
    with h5py.File(order_metric_path, "r") as f:
        order_metric_dict = {
            k: (f[k].asstr()[...] if k == "filenames_vec" else f[k][...])
            for k in f.keys()
        }

    run_and_filenames_vec = get_run_and_filenames_vec_without_test(
        order_metric_dict["filenames_vec"], nr_networks_per_avg)

    # first, get the indices of the filenames in filenames_vec in the order metric dict that correspond to the
    # filenames in run_and_filenames_vec
    indices = [np.where(
        order_metric_dict["filenames_vec"] == run_and_filename)[0].item()
        for run_and_filename in run_and_filenames_vec]

    # create a second filtered order metric dict that only contains the entries where the filename is in filenames_vec
    # exclude here the keys "q_l_mat_values" and "q_l_mat_uncertainties"
    order_metric_dict_filtered = {key: value[indices] for key, value in 
                                  order_metric_dict.items() if key not in 
                                  ["q_l_mat_values", "q_l_mat_uncertainties"]}

    # sort all entries in the filtered order metric dict
    sorted_indices = np.argsort(
        order_metric_dict_filtered["bond_bending_const_vec"][:])
    order_metric_dict_without_test = {key: value[sorted_indices] for key, value 
                                      in order_metric_dict_filtered.items()}

    return order_metric_dict, order_metric_dict_without_test


def get_order_metric_dict_avg(order_metric_dict_without_test, 
                              nr_networks_per_avg, 
                              total_nr_networks, 
                              nr_avg_spectra):

    # the values of the order_metric_dict_without_test dict are vectors of length total_nr_networks
    # create a new dict with values of length nr_avg_spectra, where each entry is the mean of nr_networks_per_avg consecutive entries in the original dict 
    # exclude here the filenames vec, since it is the only one that contains strings and not numerical values
    order_metric_dict_avg = {}

    for key, vec in order_metric_dict_without_test.items():
        # Skip the string vector
        if key == "filenames_vec":
            continue
        
        vec = np.array(vec)  # ensure numpy array

        if len(vec) != total_nr_networks:
            raise ValueError(f"Vector for key '{key}' is not length {total_nr_networks}.")

        # Reshape into nr_avg_spectra x nr_networks_per_avg and take mean along axis 1
        new_vec = unumpy.uarray(
            vec.reshape(nr_avg_spectra, nr_networks_per_avg).mean(axis=1),
            vec.reshape(nr_avg_spectra, nr_networks_per_avg).std(axis=1))
        order_metric_dict_avg[key] = new_vec

    return order_metric_dict_avg


def create_r_t_dict(sorted_filenames_vec, 
                    bond_bending_const_vec_avg, 
                    r_t_path, 
                    nr_considered_spectra, 
                    nr_spectra_per_avg, 
                    nr_avg_spectra, 
                    inverse_method_data_path, 
                    dataset_name, 
                    sim_filename_addition=""):

    # load the reflection spectra of all total_nr_networks networks in the order of increasing bond bending constant
    # into an array with the frequencies on the 0 dimension and the reflection spectrum on the 1 dimension

    r_t_dict_filenames_vec = []
    for sorted_filename in sorted_filenames_vec:
        r_t_dict_filenames_vec.extend([sorted_filename
            +f"_for_sim{sim_filename_addition}_r_t_n_1.5_{prop_dir}r_t_only.hdf5" 
            for prop_dir in ["x_", "y_", ""]])

    # load the r_t_only simulation and get the frequencies and the reflection spectrum
    with h5py.File(r_t_path+ r_t_dict_filenames_vec[0], "r") as f:
        freqs = f["freqs"][:]
        reflection = f["reflection"][:]

    # create an array with the reflection spectra of all total_nr_networks networks in the order of increasing bond bending constant
    reflection_spectra = np.zeros((len(freqs), nr_considered_spectra))
    for i in range(nr_considered_spectra):
        r_t_dict_filename = r_t_dict_filenames_vec[i]
        with h5py.File(r_t_path+ r_t_dict_filename, "r") as f:
            reflection_spectra[:, i] = f["reflection"][:]

    # avg the reflection spectra in groups of nr_spectra_per_avg to get nr_avg_spectra reflection spectra that correspond to the nr_avg_spectra avg order metric values
    reflection_spectra_avg = np.zeros((len(freqs), nr_avg_spectra))
    reflection_spectra_std = np.zeros((len(freqs), nr_avg_spectra))
    for i in range(nr_avg_spectra):
        reflection_spectra_avg[:, i] = (
            reflection_spectra[:, i*nr_spectra_per_avg:(
                (i+1)*nr_spectra_per_avg)].mean(axis=1))
        reflection_spectra_std[:, i] = (
            reflection_spectra[:, i*nr_spectra_per_avg:(
                (i+1)*nr_spectra_per_avg)].std(axis=1))

    # Create the directory if it doesn't exist
    os.makedirs(os.path.dirname(inverse_method_data_path), exist_ok=True)

    # save the avg reflection spectra and the corresponding frequencies and the bond bending constant values in a new hdf5 file
    with h5py.File(inverse_method_data_path+dataset_name, "w") as f:
        f.create_dataset("freqs", data=freqs)
        f.create_dataset("reflection_spectra_avg", data=reflection_spectra_avg)
        f.create_dataset("reflection_spectra_std", data=reflection_spectra_std)
        f.create_dataset("bond_bending_const_vec_avg", 
                         data=bond_bending_const_vec_avg)

    return


def load_r_t_dict(inverse_method_data_path, dataset_name):

    # load the bond_bending_const_reflection_spectra_avg dataset
    with h5py.File(inverse_method_data_path+dataset_name, "r") as f:
        freqs = f["freqs"][:]
        reflection_spectra_avg = f["reflection_spectra_avg"][:]
        reflection_spectra_std = f["reflection_spectra_std"][:]
        bond_bending_const_vec_avg = f["bond_bending_const_vec_avg"][:]

    reflection_spectra_avg = unumpy.uarray(reflection_spectra_avg, 
                                           reflection_spectra_std)

    return freqs, reflection_spectra_avg, bond_bending_const_vec_avg


def get_test_filenames_vec(order_metric_dict, 
                           nr_runs, 
                           nr_networks_per_avg, 
                           sim_filename_addition=""):

    # find all indices in the order_metric_dict["filenames_vec"] where the filename contains any of the strings that will be test networks
    test_indices = [i for i, filename in 
                    enumerate(order_metric_dict["filenames_vec"]) 
                    if any(f"run_{j}" in filename for j in 
                           range(nr_networks_per_avg+1, nr_runs+1))]

    # sort the test_indices by the bond_bending_const_vec values in ascending order
    test_indices = sorted(test_indices, key=lambda i: 
                          order_metric_dict["bond_bending_const_vec"][i])

    test_filenames_vec = []
    for i in test_indices:
        test_filenames_vec.extend([order_metric_dict["filenames_vec"][i]
                                   +f"_for_sim{sim_filename_addition}_r_t_n_1.5_{prop_dir}r_t_only.hdf5" 
                                   for prop_dir in ["x_", "y_", ""]])

    return test_filenames_vec, test_indices


def plot_misfit_fct_single_beta_from_data(misfit_fct_plot_path, 
                                          bond_bending_const_vec_avg, 
                                          misfit_fct, 
                                          beta_index, 
                                          bond_bending_const_test=None,
                                          avg_misfit_fct=True,
                                          test_index=None,
                                          misfit_fct_ylims=None,
                                          figsize=(6, 4),
                                          labels=None,
                                          only_small_beta=False,
                                          misfit_fct_exponent=None):

    # set a larger font size for the plots
    plt.rcParams.update({"font.size": 16})

    # plot the integrated squared subtraction as a function of the bond bending constant values
    # with error bars that correspond to the standard deviation of the reflection spectra in each group of 10
    x = bond_bending_const_vec_avg

    # check if misfit_fct is a list or just one array
    if isinstance(misfit_fct, list):
        y_list = [unumpy.nominal_values(mf) for mf in misfit_fct]
        y_err_list = [unumpy.std_devs(mf) for mf in misfit_fct]

        if labels is not None and len(labels) != len(misfit_fct):
            raise ValueError("Length of labels list must match length of misfit_fct list.")
        
    else:
        y = unumpy.nominal_values(misfit_fct)
        yerr = unumpy.std_devs(misfit_fct)

    if avg_misfit_fct:
        ylabel = r"$\langle \chi(\beta) \rangle$"
        plot_filename = f"misfit_function_vs_bond_bending_const_{beta_index}.pdf"
    else:
        ylabel = r"$\chi(\beta)$"
        plot_filename = f"misfit_function_vs_bond_bending_const_{beta_index}_test_{test_index}.pdf"

    if only_small_beta:
        fig, (ax1, ax2) = plt.subplots(
                        1, 2, sharey=True, figsize=figsize,
                        gridspec_kw={"width_ratios": [1,2]}
                    )
    else:
        fig, (ax1, ax2) = plt.subplots(
                1, 2, sharey=True, figsize=figsize,
                gridspec_kw={"width_ratios": [4, 1]}
            )

    # Plot on both axes
    for ax in (ax1, ax2):
        if isinstance(misfit_fct, list):
            for y_vals, y_err_vals, label in zip(y_list, y_err_list, labels):
                ax.errorbar(
                    x, y_vals, yerr=y_err_vals,
                    fmt="o", ms=8, capsize=5, label=label
                )
        else:
            ax.errorbar(
                x, y, yerr=yerr,
                fmt="o", ms=8, capsize=5, color="black"
            )
        if bond_bending_const_test is not None:
            ax.axvline(
                x=bond_bending_const_test,
                color="green", linestyle="--"
            )

    # Set x-limits for the "broken" axis
    if only_small_beta:
        ax1.set_xlim(-0.002, 0.012)
        ax2.set_xlim(0.03, 0.62)
    else:
        # Set x-limits for the "broken" axis
        ax1.set_xlim(-0.2, 2.2)
        ax2.set_xlim(4.5, 10.5)
    # Labels
    ax1.set_xlabel(r"$\beta$")
    ax1.set_ylabel(ylabel)
    ax2.set_xlabel(r"$\beta$")

    
    # set the y-limits to the same values for all plots
    if misfit_fct_ylims is not None:
        ax1.set_ylim(misfit_fct_ylims)
        ax2.set_ylim(misfit_fct_ylims)

    if misfit_fct_exponent is not None:
        formatter = ScalarFormatter(useMathText=True)
        formatter.set_powerlimits(
            (misfit_fct_exponent, misfit_fct_exponent)
        )

    ax1.yaxis.set_major_formatter(formatter)
    ax2.yaxis.set_major_formatter(formatter)

    # Remove spines and ticks where the break is
    ax1.spines["right"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.yaxis.tick_right()
    ax2.tick_params(labelleft=False)
    # Draw diagonal break marks
    d = 0.013
    kwargs = dict(color="k", clip_on=False)
    ax1.plot((1-d, 1+d), (-d, +d), transform=ax1.transAxes, **kwargs, lw=1)
    ax1.plot((1-d, 1+d), (1-d, 1+d), transform=ax1.transAxes, **kwargs, lw=1)
    if only_small_beta:
        e= 0.007
    else:
        e= 0.05
    
    ax2.plot((-e, +e), (-d, +d), transform=ax2.transAxes, **kwargs, lw=1)
    ax2.plot((-e, +e), (1-d, 1+d), transform=ax2.transAxes, **kwargs, lw=1)
    if labels is not None:
        if only_small_beta:
            leg = ax2.legend(
                loc="upper right"
            )
        else:
            leg = ax1.legend(
                loc="upper right", 
                bbox_to_anchor=(1.35, 1.0), 
                fontsize=12
            )
        leg.set_in_layout(False) 
        
        # Bring ax1 (and its legend) to the front so ax2 doesn't cover it
        ax1.set_zorder(10)
    plt.tight_layout()
    plt.savefig(misfit_fct_plot_path +plot_filename, dpi=300)
    plt.close()

    return


from matplotlib import colors

def plot_misfit_fct_heatmap_from_data(
    misfit_fct_plot_path,
    bond_bending_const_vec_avg,
    misfit_fct_array,
    inverse_method_data_label_vec,
    formatted_xticks,
    avg_misfit_fct=True,
    beta_index="",
    dataset_index=None,
    test_index=None,
    misfit_fct_ylims=None,
    plot_filename_addition="",
    log_scale=False,
):

    # set a larger font size for the plots
    plt.rcParams.update({"font.size": 16})

    data = unumpy.nominal_values(misfit_fct_array)

    if misfit_fct_ylims is None:
        misfit_fct_ylims = (data.min(), data.max())

    if avg_misfit_fct:
        clabel = r"$\langle \chi(\beta) \rangle$"
        plot_filename = (
            f"avg_misfit_function_vs_bond_bending_const_"
            f"{beta_index}{plot_filename_addition}.pdf"
        )
    else:
        clabel = r"$\chi(\beta)$"
        plot_filename = (
            f"misfit_function_vs_bond_bending_const_"
            f"{beta_index}_test_{test_index}{plot_filename_addition}.pdf"
        )

    plt.figure(figsize=(12, 6))

    # Choose normalization
    if log_scale:
        norm = colors.LogNorm(
            vmin=max(misfit_fct_ylims[0], np.finfo(float).tiny),
            vmax=misfit_fct_ylims[1],
        )
        heatmap = plt.imshow(
            data,
            aspect="auto",
            cmap="Greys_r",
            origin="upper",
            norm=norm,
        )
    else:
        heatmap = plt.imshow(
            data,
            aspect="auto",
            cmap="Greys_r",
            origin="upper",
            clim=misfit_fct_ylims,
        )

    cbar = plt.colorbar(heatmap)
    cbar.set_label(clabel)

    plt.xticks(
        np.arange(len(bond_bending_const_vec_avg)),
        formatted_xticks,
    )
    plt.yticks(
        np.arange(len(inverse_method_data_label_vec)),
        inverse_method_data_label_vec,
    )

    # draw the dashed green cross on top of the heatmap
    if beta_index != "" and dataset_index is not None:
        plt.axvline(x=beta_index, color="green", linestyle="--")
        plt.axhline(y=dataset_index, color="green", linestyle="--")

    plt.xlabel(r"$\beta$")
    plt.tight_layout()
    plt.savefig(misfit_fct_plot_path + plot_filename, dpi=300)
    plt.close()
   


def get_misfit_fct(reflection_spectra_avg, r_t_pathand_filename,
                   freq_integration_lims):
    # load the r_t_only simulation and get the frequencies and the reflection spectrum
    with h5py.File(
        r_t_pathand_filename, "r") as f:
        freqs = f["freqs"][:]
        reflection_test = f["reflection"][:]
    # only consider freqs within the integration limits
    filter_indices = ((freqs >= freq_integration_lims[0]) 
                      & (freqs <= freq_integration_lims[1]))
    freqs = freqs[filter_indices]
    reflection_test = reflection_test[filter_indices]
    squared_subtraction = (reflection_spectra_avg[filter_indices, :] 
                           - reflection_test[:, np.newaxis])**2
    
    misfit_fct = (1/(freqs[-1] - freqs[0]) 
                  * np.trapezoid(squared_subtraction, freqs, axis=0))
    
    return misfit_fct


def plot_all_misfit_fcts_from_data(r_t_path, 
                                       inverse_method_plot_path, 
                                       target_nr, 
                                       nr_spectra_per_avg,
                                       nr_test_runs, 
                                       nr_betas, 
                                       nr_prop_dirs, 
                                       freq_integration_lims, 
                                       order_metric_dict, 
                                       test_indices, 
                                       test_filenames_vec, 
                                       bond_bending_const_vec_avg, 
                                       reflection_spectra_avg,
                                       misfit_fct_ylims=None,
                                       plot_filename_addition="",
                                       misfit_fct_exponent=None):

    misfit_fct_plot_path = (
        inverse_method_plot_path 
        + f"target_{target_nr}_misfit_fcts/avg_{nr_spectra_per_avg}_spectrum_{freq_integration_lims[0]}_to_{freq_integration_lims[1]}_x_y_z/")
    avg_misfit_fct_plot_path = (
        inverse_method_plot_path 
        + f"target_{target_nr}_avg_misfit_fcts/avg_{nr_spectra_per_avg}_spectrum_{freq_integration_lims[0]}_to_{freq_integration_lims[1]}_x_y_z/")
    os.makedirs(os.path.dirname(misfit_fct_plot_path), exist_ok=True)
    os.makedirs(os.path.dirname(avg_misfit_fct_plot_path), exist_ok=True)

    for beta_index in range(nr_betas):
    
        bond_bending_const_test = (
            order_metric_dict["bond_bending_const_vec"][
                test_indices[beta_index*nr_test_runs]])

        for test_index in range(nr_test_runs*nr_prop_dirs):
            current_test_index = (
                beta_index*nr_test_runs*nr_prop_dirs + test_index)
            
            misfit_fct = get_misfit_fct(
                reflection_spectra_avg, r_t_path+test_filenames_vec[current_test_index],
                freq_integration_lims)

            plot_misfit_fct_single_beta_from_data(
            misfit_fct_plot_path, bond_bending_const_vec_avg, 
            misfit_fct, beta_index, bond_bending_const_test,
            avg_misfit_fct=False, test_index=str(test_index)+plot_filename_addition, 
            misfit_fct_ylims=misfit_fct_ylims,
            misfit_fct_exponent=misfit_fct_exponent)

            if test_index == 0:
                avg_misfit_fct = (
                    1/(nr_test_runs*nr_prop_dirs) * misfit_fct)
            else:
                avg_misfit_fct += (
                    1/(nr_test_runs*nr_prop_dirs) * misfit_fct)

        print(f"Plotting beta index {beta_index} and beta {bond_bending_const_test}")

        plot_misfit_fct_single_beta_from_data(
            avg_misfit_fct_plot_path, bond_bending_const_vec_avg, 
            avg_misfit_fct, str(beta_index)+plot_filename_addition, bond_bending_const_test,
            avg_misfit_fct=True, test_index=None,
            misfit_fct_ylims=misfit_fct_ylims,
            misfit_fct_exponent=misfit_fct_exponent)

    return


def get_order_metric_and_reflection_data(
        order_metric_path, 
        r_t_path, 
        inverse_method_data_path,
        nr_networks_per_avg,
        nr_spectra_per_avg,
        nr_avg_spectra,
        nr_considered_spectra,
        total_nr_networks,
        target_nr=1, 
        dataset_name=None, 
        sim_filename_addition="",
        ):
    
    if dataset_name is None:
        dataset_name = (
            f"target_{target_nr}_spectra_avg_{nr_spectra_per_avg}_x_y_z.hdf5")

    inverse_method_data_path += f"target_{target_nr}/"

    order_metric_dict, order_metric_dict_without_test = (
        get_order_metrics_dict(order_metric_path, nr_networks_per_avg))
    order_metric_dict_avg = get_order_metric_dict_avg(
        order_metric_dict_without_test, nr_networks_per_avg, total_nr_networks, 
        nr_avg_spectra)

    # if the dataset doesn't exist yet, create it by loading the r_t_only simulations and avg them according to the order metric values
    if not os.path.exists(inverse_method_data_path+dataset_name):
        create_r_t_dict(
            order_metric_dict_without_test["filenames_vec"], 
            unumpy.nominal_values(
                order_metric_dict_avg["bond_bending_const_vec"]), r_t_path, 
            nr_considered_spectra, nr_spectra_per_avg, nr_avg_spectra, 
            inverse_method_data_path, dataset_name, 
            sim_filename_addition=sim_filename_addition)

    freqs, reflection_spectra_avg, bond_bending_const_vec_avg = load_r_t_dict(
        inverse_method_data_path, dataset_name)
    
    return [order_metric_dict, reflection_spectra_avg, bond_bending_const_vec_avg]


def plot_misfit_fcts(order_metric_path, 
                         r_t_path, 
                         inverse_method_data_path, 
                         inverse_method_plot_path, 
                         nr_runs, 
                         nr_betas, 
                         nr_networks_per_avg,
                         nr_prop_dirs=3, 
                         freq_integration_lims=(0.1, 0.7), 
                         target_nr=1, 
                         dataset_name=None, 
                         sim_filename_addition="",
                         plot_filename_addition="",
                         misfit_fct_ylims=None,
                         misfit_fct_exponent=None):

    nr_test_runs = nr_runs - nr_networks_per_avg
    total_nr_networks = nr_networks_per_avg * nr_betas

    nr_spectra_per_avg = nr_networks_per_avg * nr_prop_dirs
    nr_avg_spectra = total_nr_networks // nr_networks_per_avg
    nr_considered_spectra = nr_avg_spectra * nr_spectra_per_avg

    order_metric_dict, reflection_spectra_avg, bond_bending_const_vec_avg = get_order_metric_and_reflection_data(
        order_metric_path, r_t_path, inverse_method_data_path,
        nr_networks_per_avg, nr_spectra_per_avg, nr_avg_spectra, 
        nr_considered_spectra, total_nr_networks,
        target_nr=target_nr, dataset_name=dataset_name, 
        sim_filename_addition=sim_filename_addition)
    
    test_filenames_vec, test_indices = get_test_filenames_vec(
        order_metric_dict, nr_runs, nr_networks_per_avg, 
        sim_filename_addition=sim_filename_addition)

    plot_all_misfit_fcts_from_data(
        r_t_path, inverse_method_plot_path, target_nr, nr_spectra_per_avg, 
        nr_test_runs, nr_betas, nr_prop_dirs, freq_integration_lims, 
        order_metric_dict, test_indices, test_filenames_vec, 
        bond_bending_const_vec_avg, reflection_spectra_avg, 
        misfit_fct_ylims=misfit_fct_ylims,
        plot_filename_addition=plot_filename_addition,
        misfit_fct_exponent=misfit_fct_exponent)

    return


def plot_all_misfit_fcts_from_r_t_dict(order_metric_path,
                                       r_t_path,
                                       inverse_method_data_path,
                                       r_t_path_single_spectrum,
                                       r_t_filenames, 
                                       misfit_fct_plot_path,
                                       nr_betas, 
                                       nr_networks_per_avg,
                                       dataset_name=None, 
                                       plot_filename_addition="",
                                       nr_prop_dirs=3, 
                                       freq_integration_lims=(0.1, 0.7), 
                                       target_nr=1, 
                                       sim_filename_addition="",
                                       misfit_fct_ylims=None):

    total_nr_networks = nr_networks_per_avg * nr_betas

    nr_spectra_per_avg = nr_networks_per_avg * nr_prop_dirs
    nr_avg_spectra = total_nr_networks // nr_networks_per_avg
    nr_considered_spectra = nr_avg_spectra * nr_spectra_per_avg

    order_metric_dict, reflection_spectra_avg, bond_bending_const_vec_avg = get_order_metric_and_reflection_data(
        order_metric_path, r_t_path, inverse_method_data_path,
        nr_networks_per_avg, nr_spectra_per_avg, nr_avg_spectra, 
        nr_considered_spectra, total_nr_networks,
        target_nr=target_nr, dataset_name=dataset_name, 
        sim_filename_addition=sim_filename_addition)
    
    os.makedirs(os.path.dirname(misfit_fct_plot_path), exist_ok=True)

    for test_index, r_t_filename in enumerate(r_t_filenames):

        misfit_fct = get_misfit_fct(
            reflection_spectra_avg, r_t_path_single_spectrum+r_t_filename, freq_integration_lims)

        plot_misfit_fct_single_beta_from_data(
            misfit_fct_plot_path, bond_bending_const_vec_avg, 
            misfit_fct, test_index, bond_bending_const_test=None,
            avg_misfit_fct=False, test_index=plot_filename_addition, 
            misfit_fct_ylims=misfit_fct_ylims)

        if len(r_t_filenames) > 0:
            if test_index == 0:
                avg_misfit_fct = (
                    1/len(r_t_filenames) * misfit_fct)
            else:
                avg_misfit_fct += (
                    1/len(r_t_filenames) * misfit_fct)
            
    if len(r_t_filenames) > 0:
        plot_misfit_fct_single_beta_from_data(
            misfit_fct_plot_path, bond_bending_const_vec_avg, 
            avg_misfit_fct, "avg_"+plot_filename_addition, 
            bond_bending_const_test=None,
            avg_misfit_fct=True,
            misfit_fct_ylims=misfit_fct_ylims)

    return


def plot_misfit_fcts_multiple_networks_from_r_t_dict(order_metric_path_vec, 
                              r_t_path_vec, 
                              inverse_method_data_path_vec, 
                              inverse_method_data_label_vec,
                              r_t_path_single_spectrum,
                              r_t_filenames, 
                              misfit_fct_plot_path, 
                              nr_betas, 
                              nr_networks_per_avg,
                              nr_prop_dirs=3, 
                              freq_integration_lims=(0.1, 0.7), 
                              target_nr_vec=[1], 
                              dataset_name_vec=[None], 
                              sim_filename_addition_vec=[""],
                              plot_filename_addition="",
                              misfit_fct_ylims=None,
                              figsize=(6, 4),
                              only_small_beta=False,
                              start_at_color=0,
                              misfit_fct_exponent=None):

    # Get the default color cycle
    default_cycle = plt.rcParams['axes.prop_cycle']
    colors = default_cycle.by_key()['color']

    # Rotate the colors to start at the third color (green)
    rotated_colors = colors[start_at_color:] + colors[:start_at_color]
    plt.rcParams['axes.prop_cycle'] = cycler.cycler(color=rotated_colors)

    # check if all arguments that are lists have the same length
    if not (len(order_metric_path_vec) == len(r_t_path_vec) == len(inverse_method_data_path_vec) == len(inverse_method_data_label_vec) == len(target_nr_vec) == len(dataset_name_vec) == len(sim_filename_addition_vec)):
        raise ValueError("All input lists must have the same length.")

    total_nr_networks = nr_networks_per_avg * nr_betas

    nr_spectra_per_avg = nr_networks_per_avg * nr_prop_dirs
    nr_avg_spectra = total_nr_networks // nr_networks_per_avg
    nr_considered_spectra = nr_avg_spectra * nr_spectra_per_avg

    os.makedirs(os.path.dirname(misfit_fct_plot_path), exist_ok=True)

    reflection_spectra_avg_vec = []

    for order_metric_path, r_t_path, inverse_method_data_path, target_nr, dataset_name, sim_filename_addition in zip(
        order_metric_path_vec, r_t_path_vec, inverse_method_data_path_vec, target_nr_vec, dataset_name_vec, sim_filename_addition_vec):

        order_metric_dict, reflection_spectra_avg, bond_bending_const_vec_avg = get_order_metric_and_reflection_data(
        order_metric_path, r_t_path, inverse_method_data_path,
        nr_networks_per_avg, nr_spectra_per_avg, nr_avg_spectra, 
        nr_considered_spectra, total_nr_networks,
        target_nr=target_nr, dataset_name=dataset_name, 
        sim_filename_addition=sim_filename_addition)
        
        reflection_spectra_avg_vec.append(reflection_spectra_avg)

    shape = (len(reflection_spectra_avg_vec), len(bond_bending_const_vec_avg))
    misfit_fct_avg_array = unumpy.uarray(np.zeros(shape), np.zeros(shape))
    
    for test_index, r_t_filename in enumerate(r_t_filenames):

        misfit_fct_array = unumpy.uarray(np.zeros(shape), np.zeros(shape))
    
        for i, reflection_spectra_avg in enumerate(reflection_spectra_avg_vec):

            misfit_fct = get_misfit_fct(
                reflection_spectra_avg, r_t_path_single_spectrum+r_t_filename, freq_integration_lims)

            # save misfit_fct in the array for the current dataset and bond bending constant values
            misfit_fct_array[i, :] = misfit_fct
            misfit_fct_avg_array[i, :] += (1/len(r_t_filenames) * misfit_fct)

        # plot the misfit functions on top of each other
        plot_misfit_fct_single_beta_from_data(misfit_fct_plot_path, 
                                          bond_bending_const_vec_avg, 
                                          [misfit_fct_array[i, :] for i in range(len(reflection_spectra_avg_vec))], 
                                          plot_filename_addition, 
                                          bond_bending_const_test=None,
                                          avg_misfit_fct=False,
                                          test_index=test_index,
                                          misfit_fct_ylims=misfit_fct_ylims,
                                          figsize=figsize,
                                          labels=inverse_method_data_label_vec,
                                          only_small_beta=only_small_beta,
                                          misfit_fct_exponent=misfit_fct_exponent)

    # plot the misfit functions on top of each other
    plot_misfit_fct_single_beta_from_data(misfit_fct_plot_path, 
                                      bond_bending_const_vec_avg, 
                                      [misfit_fct_avg_array[i, :] for i in range(len(reflection_spectra_avg_vec))], 
                                      plot_filename_addition, 
                                      bond_bending_const_test=None,
                                      avg_misfit_fct=True,
                                      test_index=test_index,
                                      misfit_fct_ylims=misfit_fct_ylims,
                                      figsize=figsize,
                                      labels=inverse_method_data_label_vec,
                                      only_small_beta=only_small_beta,
                                      misfit_fct_exponent=misfit_fct_exponent)

    # for each network type, print the beta value where the misfit function
    # is minimal and print this minimal value of the misfit fct
    for i in range(len(reflection_spectra_avg_vec)):
        min_index = unumpy.nominal_values(misfit_fct_avg_array[i, :]).argmin()
        min_beta = bond_bending_const_vec_avg[min_index]
        min_misfit_fct = misfit_fct_avg_array[i, :][min_index]
        print(f"Network type {inverse_method_data_label_vec[i]}: beta value where misfit function is minimal: {min_beta}, minimal value of misfit function: {min_misfit_fct}")

    return


def plot_misfit_fcts_heatmaps_from_r_t_dict(order_metric_path_vec, 
                              r_t_path_vec, 
                              inverse_method_data_path_vec, 
                              inverse_method_data_label_vec,
                              r_t_path_single_spectrum,
                              r_t_filenames, 
                              misfit_fct_plot_path, 
                              nr_betas, 
                              nr_networks_per_avg,
                              nr_prop_dirs=3, 
                              freq_integration_lims=(0.1, 0.7), 
                              target_nr_vec=[1], 
                              dataset_name_vec=[None], 
                              sim_filename_addition_vec=[""],
                              plot_filename_addition="",
                              misfit_fct_ylims=None,
                              log_scale=False):

    # check if all arguments that are lists have the same length
    if not (len(order_metric_path_vec) == len(r_t_path_vec) == len(inverse_method_data_path_vec) == len(inverse_method_data_label_vec) == len(target_nr_vec) == len(dataset_name_vec) == len(sim_filename_addition_vec)):
        raise ValueError("All input lists must have the same length.")

    total_nr_networks = nr_networks_per_avg * nr_betas

    nr_spectra_per_avg = nr_networks_per_avg * nr_prop_dirs
    nr_avg_spectra = total_nr_networks // nr_networks_per_avg
    nr_considered_spectra = nr_avg_spectra * nr_spectra_per_avg

    os.makedirs(os.path.dirname(misfit_fct_plot_path), exist_ok=True)

    reflection_spectra_avg_vec = []

    for order_metric_path, r_t_path, inverse_method_data_path, target_nr, dataset_name, sim_filename_addition in zip(
        order_metric_path_vec, r_t_path_vec, inverse_method_data_path_vec, target_nr_vec, dataset_name_vec, sim_filename_addition_vec):

        order_metric_dict, reflection_spectra_avg, bond_bending_const_vec_avg = get_order_metric_and_reflection_data(
        order_metric_path, r_t_path, inverse_method_data_path,
        nr_networks_per_avg, nr_spectra_per_avg, nr_avg_spectra, 
        nr_considered_spectra, total_nr_networks,
        target_nr=target_nr, dataset_name=dataset_name, 
        sim_filename_addition=sim_filename_addition)
        
        reflection_spectra_avg_vec.append(reflection_spectra_avg)

    formatted_xticks = [
        f"{val:.2f}" if i == 0 else f"{val:.1f}" 
        for i, val in enumerate(bond_bending_const_vec_avg)
    ]
    shape = (len(reflection_spectra_avg_vec), len(bond_bending_const_vec_avg))
    misfit_fct_avg_array = unumpy.uarray(np.zeros(shape), np.zeros(shape))
    
    for test_index, r_t_filename in enumerate(r_t_filenames):

        misfit_fct_array = unumpy.uarray(np.zeros(shape), np.zeros(shape))
    
        for i, reflection_spectra_avg in enumerate(reflection_spectra_avg_vec):

            misfit_fct = get_misfit_fct(
                reflection_spectra_avg, r_t_path_single_spectrum+r_t_filename, freq_integration_lims)

            # save misfit_fct in the array for the current dataset and bond bending constant values
            misfit_fct_array[i, :] = misfit_fct
            misfit_fct_avg_array[i, :] += (1/len(r_t_filenames) * misfit_fct)

        # plot a heatmap of the misfit_fct_array
        plot_misfit_fct_heatmap_from_data(misfit_fct_plot_path, 
                            bond_bending_const_vec_avg, 
                            misfit_fct_array,
                            inverse_method_data_label_vec,
                            formatted_xticks,
                            avg_misfit_fct=False,
                            beta_index=plot_filename_addition,
                            test_index=test_index,
                            misfit_fct_ylims=misfit_fct_ylims,
                            log_scale=log_scale)

    # plot a heatmap of the misfit_fct_array
    plot_misfit_fct_heatmap_from_data(misfit_fct_plot_path, 
                        bond_bending_const_vec_avg, 
                        misfit_fct_avg_array,
                        inverse_method_data_label_vec,
                        formatted_xticks,
                        avg_misfit_fct=True,
                        beta_index=plot_filename_addition,
                        test_index=test_index,
                        misfit_fct_ylims=misfit_fct_ylims,
                        log_scale=log_scale)

    return


def plot_misfit_fcts_heatmaps(order_metric_path_vec, 
                              r_t_path_vec, 
                              inverse_method_data_path_vec, 
                              inverse_method_data_label_vec,
                              inverse_method_plot_path_vec, 
                              nr_runs, 
                              nr_betas, 
                              nr_networks_per_avg,
                              nr_prop_dirs=3, 
                              freq_integration_lims=(0.1, 0.7), 
                              target_nr_vec=[1], 
                              dataset_name_vec=[None], 
                              sim_filename_addition_vec=[""],
                              plot_filename_addition_vec=[""],
                              misfit_fct_ylims=None,
                              log_scale=False):

    # check if all arguments that are lists have the same length
    if not (len(order_metric_path_vec) == len(r_t_path_vec) == len(inverse_method_data_path_vec) == len(inverse_method_data_label_vec) == len(inverse_method_plot_path_vec) == len(target_nr_vec) == len(dataset_name_vec) == len(sim_filename_addition_vec) == len(plot_filename_addition_vec)):
        raise ValueError("All input lists must have the same length.")

    nr_test_runs = nr_runs - nr_networks_per_avg
    total_nr_networks = nr_networks_per_avg * nr_betas

    nr_spectra_per_avg = nr_networks_per_avg * nr_prop_dirs
    nr_avg_spectra = total_nr_networks // nr_networks_per_avg
    nr_considered_spectra = nr_avg_spectra * nr_spectra_per_avg

    order_metric_dict_vec = []
    reflection_spectra_avg_vec = []
    test_filenames_vec_vec = []
    test_indices_vec = []

    for order_metric_path, r_t_path, inverse_method_data_path, target_nr, dataset_name, sim_filename_addition in zip(
        order_metric_path_vec, r_t_path_vec, inverse_method_data_path_vec, target_nr_vec, dataset_name_vec, sim_filename_addition_vec):

        order_metric_dict, reflection_spectra_avg, bond_bending_const_vec_avg = get_order_metric_and_reflection_data(
        order_metric_path, r_t_path, inverse_method_data_path,
        nr_networks_per_avg, nr_spectra_per_avg, nr_avg_spectra, 
        nr_considered_spectra, total_nr_networks,
        target_nr=target_nr, dataset_name=dataset_name, 
        sim_filename_addition=sim_filename_addition)
    
        test_filenames_vec, test_indices = get_test_filenames_vec(
            order_metric_dict, nr_runs, nr_networks_per_avg, 
            sim_filename_addition=sim_filename_addition)
        
        order_metric_dict_vec.append(order_metric_dict)
        reflection_spectra_avg_vec.append(reflection_spectra_avg)
        test_filenames_vec_vec.append(test_filenames_vec)
        test_indices_vec.append(test_indices)

    formatted_xticks = [
        f"{val:.2f}" if i == 0 else f"{val:.1f}" 
        for i, val in enumerate(bond_bending_const_vec_avg)
    ]
    shape = (len(reflection_spectra_avg_vec), len(bond_bending_const_vec_avg))

    for dataset_index, (r_t_path, inverse_method_plot_path, inverse_method_data_label, test_filenames_vec, test_indices, order_metric_dict, plot_filename_addition) in enumerate(zip(r_t_path_vec, inverse_method_plot_path_vec, inverse_method_data_label_vec, test_filenames_vec_vec, test_indices_vec, order_metric_dict_vec, plot_filename_addition_vec)):

        misfit_fct_plot_path = (
            inverse_method_plot_path 
            + f"multiple_networks_misfit_fcts/avg_{nr_spectra_per_avg}_spectrum_{freq_integration_lims[0]}_to_{freq_integration_lims[1]}_x_y_z/")
        avg_misfit_fct_plot_path = (
            inverse_method_plot_path 
            + f"multiple_networks_avg_misfit_fcts/avg_{nr_spectra_per_avg}_spectrum_{freq_integration_lims[0]}_to_{freq_integration_lims[1]}_x_y_z/")
        os.makedirs(os.path.dirname(misfit_fct_plot_path), exist_ok=True)
        os.makedirs(os.path.dirname(avg_misfit_fct_plot_path), exist_ok=True)

        for beta_index in range(nr_betas):
    
            bond_bending_const_test = (
                order_metric_dict["bond_bending_const_vec"][
                    test_indices[beta_index*nr_test_runs]])
            
            # Creates an array where every cell is initialized to 0.0 +/- 0.0
            misfit_fct_avg_array = unumpy.uarray(np.zeros(shape), np.zeros(shape))
    
            for test_index in range(nr_test_runs*nr_prop_dirs):
                current_test_index = (
                    beta_index*nr_test_runs*nr_prop_dirs + test_index)
                
                # create an array that will later be plotted as a heatmap, where one dimension corresponds to the dataset (typically different network types or bond radii)
                # and the other dimension corresponds to the bond bending constant values
                misfit_fct_array = unumpy.uarray(np.zeros(shape), np.zeros(shape))
    
                for i, reflection_spectra_avg in enumerate(reflection_spectra_avg_vec):
                    
                    misfit_fct = get_misfit_fct(
                       reflection_spectra_avg, r_t_path+test_filenames_vec[current_test_index], freq_integration_lims)
                    
                    # save misfit_fct in the array for the current dataset and bond bending constant values
                    misfit_fct_array[i, :] = misfit_fct
        
                    misfit_fct_avg_array[i, :] += (
                            1/(nr_test_runs*nr_prop_dirs) * misfit_fct)

                # plot a heatmap of the misfit_fct_array
                plot_misfit_fct_heatmap_from_data(misfit_fct_plot_path, 
                                    bond_bending_const_vec_avg, 
                                    misfit_fct_array,
                                    inverse_method_data_label_vec,
                                    formatted_xticks,
                                    avg_misfit_fct=False,
                                    beta_index=beta_index,
                                    dataset_index=dataset_index,
                                    test_index=test_index,
                                    misfit_fct_ylims=misfit_fct_ylims,
                                    plot_filename_addition=plot_filename_addition,
                                    log_scale=log_scale)

            print(f"Plotting dataset {inverse_method_data_label} with beta index {beta_index} and beta {bond_bending_const_test}")

            # plot a heatmap of the misfit_fct_array
            plot_misfit_fct_heatmap_from_data(avg_misfit_fct_plot_path, 
                                bond_bending_const_vec_avg, 
                                misfit_fct_avg_array,
                                inverse_method_data_label_vec,
                                formatted_xticks,
                                avg_misfit_fct=True,
                                beta_index=beta_index,
                                dataset_index=dataset_index,
                                test_index=test_index,
                                misfit_fct_ylims=misfit_fct_ylims,
                                plot_filename_addition=plot_filename_addition,
                                log_scale=log_scale)


def plot_order_metrics_vs_beta(order_metric_path,
                         inverse_method_plot_path,
                         nr_betas, 
                         nr_networks_per_avg,
                         nr_prop_dirs=3,
                         target_nr=1,
                         ylim=None,
                         plot_in_one_vec = ["ring_radius_mean_vec", "critical_pore_radius_vec",],
                         figsize=(6, 4),
                         only_small_beta=False):

    nr_spectra_per_avg = nr_networks_per_avg * nr_prop_dirs

    order_metric_plot_path = (
        inverse_method_plot_path
        +f"target_{target_nr}_order_metrics/avg_{nr_spectra_per_avg}/")

    # create the directory if it doesn't exist yet
    os.makedirs(order_metric_plot_path, exist_ok=True)

    total_nr_networks = nr_networks_per_avg * nr_betas
    nr_avg_spectra = total_nr_networks // nr_networks_per_avg

    order_metric_dict, order_metric_dict_without_test = (
        get_order_metrics_dict(order_metric_path, nr_networks_per_avg))
    order_metric_dict_avg = get_order_metric_dict_avg(
        order_metric_dict_without_test, nr_networks_per_avg, total_nr_networks, 
        nr_avg_spectra)
    
    # set a larger font size for the plots
    plt.rcParams.update({"font.size": 16})
    
    for key, vec in order_metric_dict.items():
        if key == "filenames_vec":
            continue
        plt.figure(figsize=figsize)
        plt.plot(vec, color="tab:blue")
        plt.xlabel("Index")
        plt.ylabel(key[:-4])
        plt.tight_layout()
        plt.savefig(f"{order_metric_plot_path}order_metric_{key[:-4]}.pdf")
        plt.close()

    if plot_in_one_vec is not None:
        x_vec = []
        y_vec = []
        yerr_vec = []
        label_vec = []

    # for each order metric, create a plot of the order metric values in the order_metric_dict_avg dict as a function of the index of the averaged vector, which corresponds to the 20 averaged networks, and save the plot to a file
    for key, vec in order_metric_dict_avg.items():

        if key == "bond_length_std_vec":
            ylabel = r"$\sigma_r$"
        elif key == "bond_angle_std_vec":
            ylabel = r"$\sigma_\theta$"
        elif key == "dihedral_angle_entropy_vec":
            ylabel = r"$h_\phi$"
        elif key == "hyperuniformity_alpha_vec":
            ylabel = r"$\alpha$"
        elif key == "uncoordinated_neighbor_distance_vec":
            ylabel = r"$r_\mathrm{u}$"
        elif key == "vertex_homogeneity_metric_vec":
            ylabel = r"$r_\mathrm{nn}$"
        elif key == "critical_pore_radius_vec":
            ylabel = r"$\delta_\mathrm{c}$"
        elif key == "anisotropy_metric_from_structure_factor_bonds_vec":
            ylabel = r"$A_\mathrm{b}$"
        elif key == "bond_orientation_entropy_vec":
            ylabel = r"$h_\mathbf{b}$"
        elif key == "coordination_nr_std_vec":
            ylabel = r"$\sigma_{Z}$"
        elif key == "coordination_nr_mean_vec":
            ylabel = r"$\overline{Z}$"
        elif key == "ring_radius_mean_vec":
            ylabel = r"$\overline{r}_s$"
        elif key == "ring_radius_std_vec":
            ylabel = r"$\sigma_{r_s}$"
        else:
            ylabel = key[:-4]

        x = unumpy.nominal_values(
            order_metric_dict_avg["bond_bending_const_vec"])
        y = unumpy.nominal_values(vec)
        yerr = unumpy.std_devs(vec)
        if only_small_beta:
            fig, (ax1, ax2) = plt.subplots(
                            1, 2, sharey=True, figsize=figsize,
                            gridspec_kw={"width_ratios": [1,2]}
                        )
        else:
            fig, (ax1, ax2) = plt.subplots(
                    1, 2, sharey=True, figsize=figsize,
                    gridspec_kw={"width_ratios": [4, 1]}
                )
        # Plot on both axes
        for ax in (ax1, ax2):
            ax.errorbar(
                x, y, yerr=yerr,
                fmt="o", ms=8, capsize=5, color="black"
            )
        # Set x-limits for the "broken" axis
        if only_small_beta:
            ax1.set_xlim(-0.002, 0.012)
            ax2.set_xlim(0.03, 0.62)
        else:
            # Set x-limits for the "broken" axis
            ax1.set_xlim(-0.2, 2.2)
            ax2.set_xlim(4.5, 10.5)
        # Labels
        ax1.set_xlabel(r"$\beta$")
        ax1.set_ylabel(ylabel)
        ax2.set_xlabel(r"$\beta$")
        # Remove spines and ticks where the break is
        ax1.spines["right"].set_visible(False)
        ax2.spines["left"].set_visible(False)
        ax2.yaxis.tick_right()
        ax2.tick_params(labelleft=False)
        # Draw diagonal break marks
        d = 0.013
        kwargs = dict(color="k", clip_on=False)
        ax1.plot((1-d, 1+d), (-d, +d), transform=ax1.transAxes, **kwargs, 
                 lw=1)
        ax1.plot((1-d, 1+d), (1-d, 1+d), transform=ax1.transAxes, **kwargs, 
                 lw=1)
        if only_small_beta:
            e= 0.007
        else:
            e= 0.05
        ax2.plot((-e, +e), (-d, +d), transform=ax2.transAxes, **kwargs, lw=1)
        ax2.plot((-e, +e), (1-d, 1+d), transform=ax2.transAxes, **kwargs, lw=1)
        plt.tight_layout()
        plt.savefig(f"{order_metric_plot_path}order_metric_{key[:-4]}_avg.pdf")
        plt.close()

        if key in plot_in_one_vec:
            if key == "ring_radius_std_vec":
                ylabel = r"$\sigma_{r_s} \cdot 10$"
                yerr = yerr*10
                y=y*10
            
            x_vec.append(x)
            yerr_vec.append(yerr)
            label_vec.append(ylabel)
            y_vec.append(y)
    
    if plot_in_one_vec is not None and len(x_vec) > 0:
        fig, (ax1, ax2) = plt.subplots(
            1, 2, sharey=True, figsize=figsize,
            gridspec_kw={"width_ratios": [4, 1]}
        )
        # Plot on both axes
        for ax in (ax1, ax2):
            for x, y, yerr, label in zip(x_vec, y_vec, yerr_vec, label_vec):
                ax.errorbar(
                    x, y, yerr=yerr,
                    fmt="o", ms=8, capsize=5, label=label
                )
        # Set x-limits for the "broken" axis
        if only_small_beta:
            ax1.set_xlim(-0.002, 0.012)
            ax2.set_xlim(0.03, 0.62)
        else:
            ax1.set_xlim(-0.2, 2.2)
            ax2.set_xlim(4.5, 10.5)
        if ylim is not None:
            ax1.set_ylim(ylim)
            ax2.set_ylim(ylim)
        # Labels
        ax1.set_xlabel(r"$\beta$")
        ax1.set_ylabel("Order metric value")
        ax2.set_xlabel(r"$\beta$")
        # Remove spines and ticks where the break is
        ax1.spines["right"].set_visible(False)
        ax2.spines["left"].set_visible(False)
        ax2.yaxis.tick_right()
        ax2.tick_params(labelleft=False)
        # Draw diagonal break marks
        d = 0.013
        kwargs = dict(color="k", clip_on=False)
        ax1.plot((1-d, 1+d), (-d, +d), transform=ax1.transAxes, **kwargs, 
                 lw=1)
        ax1.plot((1-d, 1+d), (1-d, 1+d), transform=ax1.transAxes, **kwargs, 
                 lw=1)
        if only_small_beta:
            e= 0.007
        else:
            e= 0.05
        ax2.plot((-e, +e), (-d, +d), transform=ax2.transAxes, **kwargs, lw=1)
        ax2.plot((-e, +e), (1-d, 1+d), transform=ax2.transAxes, **kwargs, lw=1)

        leg = ax1.legend(
            loc="upper left"
        )
        leg.set_in_layout(False)
        ax1.set_zorder(10)

        plt.tight_layout()
        plt.savefig(f"{order_metric_plot_path}order_metrics_avg_vs_beta_combined.pdf")
        plt.close()

    return



def plot_order_metrics_vs_network_type(order_metric_path_vec,
                         network_type_label_vec,
                         order_metric_plot_path,
                         nr_betas, 
                         nr_networks_per_avg,
                         bond_bending_const_lims=(0.01,1.0),
                         xlim=None,
                         plot_in_one_vec = ["ring_radius_mean_vec", "critical_pore_radius_vec",]):

    # create the directory if it doesn't exist yet
    os.makedirs(order_metric_plot_path, exist_ok=True)

    total_nr_networks = nr_networks_per_avg * nr_betas
    nr_avg_spectra = total_nr_networks // nr_networks_per_avg

    order_metric_dict_avg_vec = []
    for order_metric_path in order_metric_path_vec:
        order_metric_dict, order_metric_dict_without_test = (
            get_order_metrics_dict(order_metric_path, nr_networks_per_avg))
        order_metric_dict_avg = get_order_metric_dict_avg(
            order_metric_dict_without_test, nr_networks_per_avg, total_nr_networks, 
            nr_avg_spectra)
        order_metric_dict_avg_vec.append(order_metric_dict_avg)
    
    # set a larger font size for the plots
    plt.rcParams.update({"font.size": 16})

    # for each order metric, create a plot of the order metric values in the order_metric_dict_avg dict as a function of the index of the averaged vector, which corresponds to the 20 averaged networks, and save the plot to a file
    if plot_in_one_vec is not None:
        x_vec = []
        y_vec = []
        xerr_vec = []
        label_vec = []

    for key, vec in order_metric_dict_avg_vec[0].items():

        if key == "bond_length_std_vec":
            xlabel = r"$\sigma_r$"
        elif key == "bond_angle_std_vec":
            xlabel = r"$\sigma_\theta$"
        elif key == "dihedral_angle_entropy_vec":
            xlabel = r"$h_\phi$"
        elif key == "hyperuniformity_alpha_vec":
            xlabel = r"$\alpha$"
        elif key == "uncoordinated_neighbor_distance_vec":
            xlabel = r"$r_\mathrm{u}$"
        elif key == "vertex_homogeneity_metric_vec":
            xlabel = r"$r_\mathrm{nn}$"
        elif key == "critical_pore_radius_vec":
            xlabel = r"$\delta_\mathrm{c}$"
        elif key == "anisotropy_metric_from_structure_factor_bonds_vec":
            xlabel = r"$A_\mathrm{b}$"
        elif key == "bond_orientation_entropy_vec":
            xlabel = r"$h_\mathbf{b}$"
        elif key == "coordination_nr_std_vec":
            xlabel = r"$\sigma_{Z}$"
        elif key == "coordination_nr_mean_vec":
            xlabel = r"$\overline{Z}$"
        elif key == "ring_radius_mean_vec":
            xlabel = r"$\overline{r}_s$"
        elif key == "ring_radius_std_vec":
            xlabel = r"$\sigma_{r_s}$"
        else:
            xlabel = key[:-4]

        order_metric_avg = []
        
        for current_dict in order_metric_dict_avg_vec:
            
            beta_indices = np.where(
                (unumpy.nominal_values(current_dict["bond_bending_const_vec"]) >= bond_bending_const_lims[0]) &
                (unumpy.nominal_values(current_dict["bond_bending_const_vec"]) <= bond_bending_const_lims[1])
            )[0]
            
            # Now we extract the correctly aligned indices for this specific dictionary
            current_avg = np.mean(current_dict[key][beta_indices])
            order_metric_avg.append(current_avg)
        
        y = np.arange(len(order_metric_path_vec))
        x = unumpy.nominal_values(order_metric_avg)
        xerr = unumpy.std_devs(order_metric_avg)

        plt.figure(figsize=(6, 4))  
        plt.errorbar(x, y, xerr=xerr, fmt="o", ms=8, capsize=5, color="black")  
        plt.yticks(y, network_type_label_vec) 
        plt.xlabel(xlabel)
        plt.tight_layout()
        plt.savefig(f"{order_metric_plot_path}order_metric_{key[:-4]}_avg_vs_network_type.pdf")
        plt.close()

        if key in plot_in_one_vec:
            if key == "coordination_nr_mean_vec":
                xlabel = r"$\overline{Z}/10$"
                xerr = xerr/10
                x=x/10
            
            x_vec.append(x)
            xerr_vec.append(xerr)
            label_vec.append(xlabel)
            y_vec.append(y)
            
        
    if plot_in_one_vec is not None and len(x_vec) > 0:
        plt.figure(figsize=(6, 4))
        for x, y, xerr, label in zip(x_vec, y_vec, xerr_vec, label_vec):
            plt.errorbar(x, y, xerr=xerr, fmt="o", ms=8, capsize=5, label=label)
        plt.yticks(y_vec[0], network_type_label_vec)  # Assuming all y_vec are the same
        plt.xlabel("Order metric value")
        if not xlim is None:
            plt.xlim(xlim)
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"{order_metric_plot_path}order_metrics_avg_vs_network_type_combined.pdf")
        plt.close()

    return


def plot_avg_reflection_spectra(inverse_method_data_path, 
                                inverse_method_plot_path,
                                nr_networks_per_avg,
                                nr_prop_dirs=3, 
                                freq_integration_lims=(0.1, 0.7), 
                                target_nr=1, 
                                dataset_name=None,
                                beta_values = [0.2, 0.8, 10.0],
                                beta_labels = None,
                                ylims=(0, 0.32),
                                ylabel=None,
                                other_spectra_paths=[],
                                other_spectra_labels=[],
                                other_spectra_factors=[],
                                ls_vec=None,
                                color_vec=None,
                                plot_filename_addition="",
                                figsize=(6, 4),
                                legend_fontsize=16,
                                legend_loc="lower right"):
    
    nr_spectra_per_avg = nr_networks_per_avg * nr_prop_dirs

    if dataset_name is None:
        dataset_name = (
            f"target_{target_nr}_spectra_avg_{nr_spectra_per_avg}_x_y_z.hdf5")
        
    # if the linestyles is None, use solid lines
    if ls_vec is None:
        ls_vec = ["-" for _ in range(len(beta_values)+len(other_spectra_paths))]

    # if the colors is None, use the default color cycle
    if color_vec is None:
        color_vec = plt.rcParams['axes.prop_cycle'].by_key()['color'][:len(beta_values)+len(other_spectra_paths)]

    if ylabel is None:
        ylabel = r"Reflectance $\langle R(\nu, \beta) \rangle$"

    inverse_method_data_path += f"target_{target_nr}/"
    avg_reflection_spectra_plot_path = (
        inverse_method_plot_path + 
        f"target_{target_nr}_avg_reflection_spectra/avg_{nr_spectra_per_avg}/")
    os.makedirs(os.path.dirname(avg_reflection_spectra_plot_path), 
                exist_ok=True)

    freqs, reflection_spectra_avg, bond_bending_const_vec_avg = load_r_t_dict(
        inverse_method_data_path, dataset_name)

    beta_indices = [np.argmin(np.abs(bond_bending_const_vec_avg - beta)) 
                    for beta in beta_values]
    
    # get the default color cycle from matplotlib
    plt.style.use('default')
    plt.rcParams.update({"font.size": 16, "legend.fontsize": legend_fontsize})
    plt.figure(figsize=figsize)

    for i, beta in enumerate(beta_values):
        if beta_labels is not None:
            label = beta_labels[i]
        else:
            label = "$\\beta={}$".format(beta)

        beta_index = beta_indices[i]
        plt.plot(freqs, 
                 unumpy.nominal_values(reflection_spectra_avg[:,beta_index]), 
                 ls=ls_vec[i] if ls_vec is not None else '-', 
                 color=color_vec[i] if color_vec is not None else None, 
                 label=label, lw=2)

    if other_spectra_paths != []:
        for i, (other_spectra_path, other_spectra_label, other_spectra_factor) in enumerate(zip(
            other_spectra_paths, other_spectra_labels, other_spectra_factors)):
            with h5py.File(other_spectra_path, "r") as f:
                freqs_other = f["freqs"][:]
                reflection_other = f["reflection"][:] * other_spectra_factor
            plt.plot(freqs_other, reflection_other, label=other_spectra_label, 
                     lw=2, ls=ls_vec[len(beta_values)+i],
                        color=color_vec[len(beta_values)+i])

    plt.xlabel(r"Frequency $\nu = \omega d / (2 \pi c)$")
    plt.ylabel(ylabel)
    plt.legend(loc=legend_loc)
    plt.xlim(freq_integration_lims)
    plt.ylim(ylims)
    plt.tight_layout()
    plt.savefig(os.path.join(avg_reflection_spectra_plot_path, 
                             f"reflectance_spectra_comparison{plot_filename_addition}.pdf"))
    plt.close()


def get_color_from_avg_reflection_spectra(inverse_method_data_path,
                                nr_networks_per_avg,
                                beta,
                                bond_length=160,
                                nr_prop_dirs=3,
                                target_nr=1, 
                                dataset_name=None,
                                ):

    nr_spectra_per_avg = nr_networks_per_avg * nr_prop_dirs

    if dataset_name is None:
        dataset_name = (
            f"target_{target_nr}_spectra_avg_{nr_spectra_per_avg}_x_y_z.hdf5")

    freqs, reflection_spectra_avg, bond_bending_const_vec_avg = load_r_t_dict(
        inverse_method_data_path, dataset_name)

    beta_index = np.argmin(np.abs(bond_bending_const_vec_avg - beta))

    wavelengths = bond_length / freqs

    reflectance = unumpy.nominal_values(reflection_spectra_avg[:,beta_index])

    wavelength_1nm_interval = np.arange(350, 750, 1)

    reflection_1nm_interval = interp1d(wavelengths, reflectance, kind='cubic', fill_value="extrapolate")(wavelength_1nm_interval)

    # Define spectral distribution
    sd = colour.SpectralDistribution(dict(zip(wavelength_1nm_interval, reflection_1nm_interval)), name="Sample")
    # Choose illuminant (D65 is common daylight)
    illuminant = colour.SDS_ILLUMINANTS['D65']
    # Convert reflectance to XYZ tristimulus values
    XYZ = colour.sd_to_XYZ(sd, illuminant=illuminant)
    # Normalize to Y=100
    XYZ = XYZ / 100
    rgb = colour.XYZ_to_sRGB(XYZ)
    rgb_clipped = np.clip(rgb, 0, 1)
    hsv = mcolors.rgb_to_hsv(rgb_clipped)
    # increase v by 0.15
    hsv[2] += 0.15
    hsv[2] = min(hsv[2], 1)
    rgb_clipped = mcolors.hsv_to_rgb(hsv)

    # get the hex code of rgb_clipped
    hex_code = mcolors.to_hex(rgb_clipped)

    return hex_code


def get_color_from_r_t_dict(r_t_data_path, bond_length=160):

    with h5py.File(r_t_data_path, "r") as f:
        freqs = f["freqs"][:]
        reflectance = f["reflection"][:]

    wavelengths = bond_length / freqs

    wavelength_1nm_interval = np.arange(350, 750, 1)

    reflection_1nm_interval = interp1d(wavelengths, reflectance, kind='cubic', fill_value="extrapolate")(wavelength_1nm_interval)

    # Define spectral distribution
    sd = colour.SpectralDistribution(dict(zip(wavelength_1nm_interval, reflection_1nm_interval)), name="Sample")
    # Choose illuminant (D65 is common daylight)
    illuminant = colour.SDS_ILLUMINANTS['D65']
    # Convert reflectance to XYZ tristimulus values
    XYZ = colour.sd_to_XYZ(sd, illuminant=illuminant)
    # Normalize to Y=100
    XYZ = XYZ / 100
    rgb = colour.XYZ_to_sRGB(XYZ)
    rgb_clipped = np.clip(rgb, 0, 1)
    hsv = mcolors.rgb_to_hsv(rgb_clipped)
    # increase v by 0.15
    hsv[2] += 0.15
    hsv[2] = min(hsv[2], 1)
    rgb_clipped = mcolors.hsv_to_rgb(hsv)

    # get the hex code of rgb_clipped
    hex_code = mcolors.to_hex(rgb_clipped)

    return hex_code


def plot_order_metrics_vs_beta_multiple_networks(
                         order_metric_path_vec,
                         labels,
                         inverse_method_plot_path,
                         nr_betas, 
                         nr_networks_per_avg,
                         nr_prop_dirs=3,
                         additional_order_metric_path=None,
                         additional_color=0,
                         ylim_dict=None,
                         legend_loc_dict=None,
                         figsize=(6, 4),
                         only_small_beta=False,
                         start_at_color=0):

    # Get the default color cycle
    default_cycle = plt.rcParams['axes.prop_cycle']
    colors = default_cycle.by_key()['color']

    additional_color = colors[additional_color % len(colors)]

    # Rotate the colors to start at the third color (green)
    rotated_colors = colors[start_at_color:] + colors[:start_at_color]
    plt.rcParams['axes.prop_cycle'] = cycler.cycler(color=rotated_colors)

    nr_spectra_per_avg = nr_networks_per_avg * nr_prop_dirs

    order_metric_plot_path = (
        inverse_method_plot_path
        +f"multiple_networks_order_metrics/avg_{nr_spectra_per_avg}/")

    # create the directory if it doesn't exist yet
    os.makedirs(order_metric_plot_path, exist_ok=True)

    total_nr_networks = nr_networks_per_avg * nr_betas
    nr_avg_spectra = total_nr_networks // nr_networks_per_avg

    order_metric_dict_vec = []
    order_metric_dict_avg_vec = []

    for order_metric_path in order_metric_path_vec:
        order_metric_dict, order_metric_dict_without_test = (
            get_order_metrics_dict(order_metric_path, nr_networks_per_avg))
        order_metric_dict_avg = get_order_metric_dict_avg(
            order_metric_dict_without_test, nr_networks_per_avg, total_nr_networks, 
            nr_avg_spectra)
        order_metric_dict_vec.append(order_metric_dict)
        order_metric_dict_avg_vec.append(order_metric_dict_avg)

    # load the additional order metrics h5 dict if provided
    if additional_order_metric_path is not None:
        with h5py.File(additional_order_metric_path, "r") as f: 
            additional_order_metric_dict = {
                key: np.array(f[key][()], dtype=np.float64) for key in f.keys()}

    # set a larger font size for the plots
    plt.rcParams.update({"font.size": 16})
    
    for key, vec in order_metric_dict_vec[0].items():
        if key == "filenames_vec":
            continue
        plt.figure(figsize=figsize)
        for vec in [d[key] for d in order_metric_dict_vec]:
            plt.plot(vec, color="tab:blue")
        plt.xlabel("Index")
        plt.ylabel(key[:-4])
        plt.tight_layout()
        plt.savefig(f"{order_metric_plot_path}order_metric_{key[:-4]}.pdf")
        plt.close()

    x_vec = []
    y_vec = []
    yerr_vec = []

    # for each order metric, create a plot of the order metric values in the order_metric_dict_avg dict as a function of the index of the averaged vector, which corresponds to the 20 averaged networks, and save the plot to a file
    for key, vec in order_metric_dict_avg_vec[0].items():

        if key in ["q_l_mat_values", "q_l_mat_uncertainties", "bond_bending_const_vec", "filenames_vec", "t_max_vec", "t_gradient_vec", "hausdorff_chirality_vec", "total_keating_energy_vec"]:
            continue

        if key == "bond_length_std_vec":
            ylabel = r"$\sigma_r$"
        elif key == "bond_angle_std_vec":
            ylabel = r"$\sigma_\theta$"
        elif key == "dihedral_angle_entropy_vec":
            ylabel = r"$h_\phi$"
        elif key == "hyperuniformity_alpha_vec":
            ylabel = r"$\alpha$"
        elif key == "uncoordinated_neighbor_distance_vec":
            ylabel = r"$r_\mathrm{u}$"
        elif key == "vertex_homogeneity_metric_vec":
            ylabel = r"$r_\mathrm{nn}$"
        elif key == "critical_pore_radius_vec":
            ylabel = r"$\delta_\mathrm{c}$"
        elif key == "anisotropy_metric_from_structure_factor_bonds_vec":
            ylabel = r"$A_\mathrm{b}$"
        elif key == "bond_orientation_entropy_vec":
            ylabel = r"$h_\mathbf{b}$"
        elif key == "coordination_nr_std_vec":
            ylabel = r"$\sigma_{Z}$"
        elif key == "coordination_nr_mean_vec":
            ylabel = r"$\overline{Z}$"
        elif key == "ring_radius_mean_vec":
            ylabel = r"$\overline{r}_s$"
        elif key == "ring_radius_std_vec":
            ylabel = r"$\sigma_{r_s}$"
        else:
            ylabel = key[:-4]

        if additional_order_metric_path is not None:
            additional_y_value = additional_order_metric_dict[key[:-4]]

        x_vec = [unumpy.nominal_values(
            order_metric_dict_avg["bond_bending_const_vec"]) for order_metric_dict_avg in order_metric_dict_avg_vec]
        y_vec = [unumpy.nominal_values(vec) for vec in [d[key] for d in order_metric_dict_avg_vec]]
        yerr_vec = [unumpy.std_devs(vec) for vec in [d[key] for d in order_metric_dict_avg_vec]]

        if key == "hyperuniformity_alpha_vec":
            # print the values of y_vec and yerr_vec for debugging
            for i, (x, y, yerr) in enumerate(zip(x_vec, y_vec, yerr_vec)):
                print(f"Network {i}: x = {x}, y = {y}, yerr = {yerr}")

        if only_small_beta:
            fig, (ax1, ax2) = plt.subplots(
                            1, 2, sharey=True, figsize=figsize,
                            gridspec_kw={"width_ratios": [1,2]}
                        )
        else:
            fig, (ax1, ax2) = plt.subplots(
                    1, 2, sharey=True, figsize=figsize,
                    gridspec_kw={"width_ratios": [4, 1]}
                )

        # if an additional value is given, draw a horizontal line across both
        # plots ax1 and ax2 at this value
        if additional_order_metric_path is not None:
            for ax in (ax1, ax2):
                ax.axhline(
                    y=additional_y_value, linestyle="--", 
                    color=additional_color,
                    label="Biological"
                )

        # Plot on both axes
        for ax in (ax1, ax2):
            for x, y, yerr, label in zip(x_vec, y_vec, yerr_vec, labels):
                ax.errorbar(
                    x, y, yerr=yerr,
                    fmt="o", ms=8, capsize=5, label=label
                )
        # Set x-limits for the "broken" axis
        if only_small_beta:
            ax1.set_xlim(-0.002, 0.012)
            ax2.set_xlim(0.03, 0.62)
        else:
            # Set x-limits for the "broken" axis
            ax1.set_xlim(-0.2, 2.2)
            ax2.set_xlim(4.5, 10.5)
        # Labels
        ax1.set_xlabel(r"$\beta$")
        ax1.set_ylabel(ylabel)
        ax2.set_xlabel(r"$\beta$")

        # set the current ylim value if the ylim dict is not None
        if ylim_dict is not None and key in ylim_dict:
            ax1.set_ylim(ylim_dict[key])
            ax2.set_ylim(ylim_dict[key])

        # Remove spines and ticks where the break is
        ax1.spines["right"].set_visible(False)
        ax2.spines["left"].set_visible(False)
        ax2.yaxis.tick_right()
        ax2.tick_params(labelleft=False)
        # Draw diagonal break marks
        d = 0.013
        kwargs = dict(color="k", clip_on=False)
        ax1.plot((1-d, 1+d), (-d, +d), transform=ax1.transAxes, **kwargs, 
                 lw=1)
        ax1.plot((1-d, 1+d), (1-d, 1+d), transform=ax1.transAxes, **kwargs, 
                 lw=1)
        if only_small_beta:
            e= 0.007
        else:
            e= 0.05
        ax2.plot((-e, +e), (-d, +d), transform=ax2.transAxes, **kwargs, lw=1)
        ax2.plot((-e, +e), (1-d, 1+d), transform=ax2.transAxes, **kwargs, lw=1)
        if labels is not None:
            if only_small_beta:
                if legend_loc_dict is not None and key in legend_loc_dict and legend_loc_dict[key] == "ax1":
                    leg = ax1.legend(bbox_to_anchor=(1.47, 1.0), )
                else:
                    leg = ax2.legend(loc="upper right"
                )
            else:
                leg = ax1.legend(
                    loc="upper right", 
                    bbox_to_anchor=(1.35, 1.0), 
                    fontsize=12
                )
            leg.set_in_layout(False) 
            
            # Bring ax1 (and its legend) to the front so ax2 doesn't cover it
            ax1.set_zorder(10)
        plt.tight_layout()
        plt.savefig(f"{order_metric_plot_path}order_metric_{key[:-4]}_avg.pdf")
        plt.close()

    return


def plot_avg_reflection_spectra_multiple_networks(inverse_method_data_path_vec, 
                                avg_reflection_spectra_plot_path,
                                nr_networks_per_avg,
                                label_vec,
                                nr_prop_dirs=3, 
                                freq_integration_lims=(0.1, 0.7), 
                                target_nr_vec=[1], 
                                dataset_name_vec=[None],
                                beta_values = [0.01],
                                ylims=(0, 0.32),
                                other_spectra_paths=[],
                                other_spectra_labels=[],
                                other_spectra_factors=[],
                                ls_vec=None,
                                color_vec=None,
                                plot_filename_addition="",
                                start_at_color=0,
                                figsize=(6, 4),
                                legend_fontsize=16,
                                legend_loc="lower right"):

    # check that all lists have the same lengths
    if not (len(inverse_method_data_path_vec) == len(target_nr_vec) == len(label_vec) == len(beta_values)):
        raise ValueError("All input lists must have the same length.")

    # if the linestyles is None, use solid lines
    if ls_vec is None:
        ls_vec = ["-" for _ in range(len(inverse_method_data_path_vec)+len(other_spectra_paths))]

    # if the colors is None, use the default color cycle
    if color_vec is None:
        color_vec = plt.rcParams['axes.prop_cycle'].by_key()['color'][:len(inverse_method_data_path_vec)+len(other_spectra_paths)]

    nr_spectra_per_avg = nr_networks_per_avg * nr_prop_dirs

    # get the default color cycle from matplotlib
    plt.style.use('default')
    plt.rcParams.update({"font.size": 16, "legend.fontsize": legend_fontsize})
    plt.figure(figsize=figsize)
    # Get the default color cycle
    default_cycle = plt.rcParams['axes.prop_cycle']
    colors = default_cycle.by_key()['color']

    # Rotate the colors to start at the third color (green)
    rotated_colors = colors[start_at_color:] + colors[:start_at_color]
    plt.rcParams['axes.prop_cycle'] = cycler.cycler(color=rotated_colors)

    if other_spectra_paths != []:
            for i, (other_spectra_path, other_spectra_label, other_spectra_factor) in enumerate(zip(
                other_spectra_paths, other_spectra_labels, other_spectra_factors)):
                with h5py.File(other_spectra_path, "r") as f:
                    freqs_other = f["freqs"][:]
                    reflection_other = f["reflection"][:] * other_spectra_factor
                plt.plot(freqs_other, reflection_other, label=other_spectra_label, 
                         lw=2, ls=ls_vec[len(inverse_method_data_path_vec)+i], color=color_vec[len(inverse_method_data_path_vec)+i])

    for i, (inverse_method_data_path, target_nr, beta, label, dataset_name) in enumerate(zip(
        inverse_method_data_path_vec, target_nr_vec, beta_values, label_vec, dataset_name_vec)):
        
        if dataset_name is None:
            dataset_name = (
                f"target_{target_nr}_spectra_avg_{nr_spectra_per_avg}_x_y_z.hdf5")
    
        inverse_method_data_path += f"target_{target_nr}/"
    
        os.makedirs(os.path.dirname(avg_reflection_spectra_plot_path), 
                    exist_ok=True)
    
        freqs, reflection_spectra_avg, bond_bending_const_vec_avg = load_r_t_dict(
            inverse_method_data_path, dataset_name)
    
        beta_index = np.argmin(np.abs(bond_bending_const_vec_avg - beta))
    
        plt.plot(freqs, 
                 unumpy.nominal_values(reflection_spectra_avg[:,beta_index]), 
                 label=label, lw=2, ls=ls_vec[i], color=color_vec[i])

    plt.xlabel(r"Frequency $\nu = \omega d / (2 \pi c)$")
    plt.ylabel(r"Reflectance $\langle R(\nu, \beta) \rangle$")
    plt.legend(loc=legend_loc)
    plt.xlim(freq_integration_lims)
    plt.ylim(ylims)
    plt.tight_layout()
    plt.savefig(os.path.join(avg_reflection_spectra_plot_path, 
                             f"reflectance_spectra_comparison{plot_filename_addition}.pdf"))
    plt.close()


def get_reflectance_peak_metric(freqs, 
                                reflection, 
                                freq_range1=(0.1, 0.3), 
                                freq_range2=(0.3, 0.45)):
    """
    From a reflectance spectrum, calculate the reflectance peak metric which
    is the ratio of the mean reflectance in a first frequency range and the 
    mean reflectance in a second frequency range
    """

    filter_indices1 = (freqs >= freq_range1[0]) & (freqs <= freq_range1[1])
    filter_indices2 = (freqs >= freq_range2[0]) & (freqs <= freq_range2[1])

    mean_reflectance1 = reflection[filter_indices1].mean()
    mean_reflectance2 = reflection[filter_indices2].mean()

    reflectance_peak_metric = (mean_reflectance1 / mean_reflectance2 
                               if mean_reflectance2 != 0 else 0)

    return reflectance_peak_metric


def get_order_metrics_reflectance_peak_correlation_matrix(
        order_metric_path, 
        r_t_path,
        inverse_method_plot_path,
        nr_runs,
        nr_betas, 
        nr_prop_dirs=3,
        target_nr=1,
        sim_filename_addition="",
        freq_range1=(0.1, 0.3), 
        freq_range2=(0.3, 0.45)):
    """
    Calculate the correlation matrix between the order metrics and the 
    reflectance peak metric
    """

    correlation_matrix_plot_path = (
        inverse_method_plot_path +f"target_{target_nr}_correlation_matrices/freq_range1_{freq_range1[0]}_to_{freq_range1[1]}_freq_range2_{freq_range2[0]}_to_{freq_range2[1]}/")
    os.makedirs(os.path.dirname(correlation_matrix_plot_path), exist_ok=True)

    total_nr_spectra = nr_runs * nr_betas * nr_prop_dirs

    order_metric_dict, order_metric_dict_without_test = (
        get_order_metrics_dict(order_metric_path, 1))

    filenames_vec = order_metric_dict["filenames_vec"]

    r_t_dict_filenames_vec = []
    for filename in filenames_vec:
        r_t_dict_filenames_vec.extend([filename
            +f"_for_sim{sim_filename_addition}_r_t_n_1.5_{prop_dir}r_t_only.hdf5" 
            for prop_dir in ["x_", "y_", ""]])

    reflectance_peak_metric_vec = np.zeros(total_nr_spectra)
    for i in range(total_nr_spectra):
        r_t_dict_filename = r_t_dict_filenames_vec[i]
        with h5py.File(r_t_path+ r_t_dict_filename, "r") as f:
            reflection = f["reflection"][:]
            freqs = f["freqs"][:]
        reflectance_peak_metric = get_reflectance_peak_metric(
            freqs, reflection, freq_range1=freq_range1, 
            freq_range2=freq_range2)
        reflectance_peak_metric_vec[i] = reflectance_peak_metric

    # determine the Pearson and Spearman correlation matrices between all
    # the lists that are values of the order metrics dict and the reflection
    # peak metric
    order_metric_keys = [key for key in order_metric_dict.keys() 
                         if key not in ["filenames_vec", "q_l_mat_values", 
                                        "q_l_mat_uncertainties", 
                                        "coordination_nr_mean_vec", 
                                        "coordination_nr_std_vec", 
                                        "t_max_vec", "t_gradient_vec", 
                                        "total_keating_energy_vec",
                                        "anisotropy_metric_from_structure_factor_vec",
                                        "ring_size_mean_vec",
                                        "ring_size_std_vec"
                                        ]]

    # turn each considered list [a, b, c] in the order metrics dict into a 
    # a list of nr_prop_dirs times the length [a,a,a,b,b,b,c,c,c] to match the 
    # length of the reflectance_peak_metric_vec, which is nr_considered_spectra
    order_metric_dict = {key: np.repeat(value, nr_prop_dirs) for key, value 
                         in order_metric_dict.items() 
                         if key in order_metric_keys}

    order_metric_values = [order_metric_dict[key] for key in order_metric_keys]
    order_metric_values.append(reflectance_peak_metric_vec)
    order_metric_keys = [key[:-4] for key in order_metric_keys]
    order_metric_keys.append("reflectance_peak_metric")
    order_metric_df = pd.DataFrame(
        {key: value for key, value in zip(order_metric_keys, order_metric_values)}
    )

    correlation_matrix_pearson = order_metric_df.corr(method="pearson")
    correlation_matrix_spearman = order_metric_df.corr(method="spearman")

    # plot the correlation matrices in two seperate heatmaps and save the plots to files
    # only plot the absolute values of the correlations
    plt.figure(figsize=(10, 8))
    plt.imshow(np.abs(correlation_matrix_pearson), cmap="Blues")
    plt.colorbar(label="Pearson Correlation")
    plt.xticks(ticks=np.arange(len(order_metric_keys)), labels=order_metric_keys, rotation=90)
    plt.yticks(ticks=np.arange(len(order_metric_keys)), labels=order_metric_keys)
    plt.tight_layout()
    plt.savefig(os.path.join(correlation_matrix_plot_path,
                             "correlation_matrix_pearson.pdf"), dpi=300)
    plt.close()

    plt.figure(figsize=(10, 8))
    plt.imshow(np.abs(correlation_matrix_spearman), cmap="Blues")
    plt.colorbar(label="Spearman Correlation")
    plt.xticks(ticks=np.arange(len(order_metric_keys)), labels=order_metric_keys, rotation=90)
    plt.yticks(ticks=np.arange(len(order_metric_keys)), labels=order_metric_keys)
    plt.tight_layout()
    plt.savefig(os.path.join(correlation_matrix_plot_path,
                             "correlation_matrix_spearman.pdf"), dpi=300)
    plt.close()



