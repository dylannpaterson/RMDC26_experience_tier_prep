import argparse
import yaml
import os
import sys

def load_config(args_namespace, config_path=None):
    """
    Loads a configuration from a YAML file and merges it with the arguments from the command line.
    Command line arguments take precedence over YAML values.
    
    Args:
        args_namespace: The argparse Namespace object.
        config_path: Path to the YAML config file. If None, it tries to find '--config' in args_namespace.
        
    Returns:
        A dictionary containing the merged configuration.
    """
    # 1. Convert Namespace to dict
    cmd_line_config = vars(args_namespace).copy()
    
    # 2. Determine config path
    if config_path is None:
        if hasattr(args_namespace, 'config') and args_namespace.config:
            config_path = args_namespace.config
        elif hasattr(args_namespace, 'cfg') and args_namespace.cfg:
            config_path = args_namespace.cfg
            
    # 3. Load YAML
    yaml_config = {}
    if config_path and os.path.exists(config_path):
        print(f"Loading configuration from {config_path}...")
        with open(config_path, 'r') as f:
            loaded_yaml = yaml.safe_load(f)
            if loaded_yaml:
                # Start with top-level keys as globals/defaults
                yaml_config = loaded_yaml.copy()
                # Check if there is a section for this script and merge it
                # Heuristic: script name without extension
                script_name = os.path.basename(sys.argv[0]).split('.')[0]
                if script_name in loaded_yaml and isinstance(loaded_yaml[script_name], dict):
                    yaml_config.update(loaded_yaml[script_name])
    
    # 4. Merge
    # Start with YAML
    merged_config = yaml_config.copy()
    
    # Override with command line arguments that are NOT None
    for key, value in cmd_line_config.items():
        if value is not None and key not in ['config', 'cfg']:
            merged_config[key] = value
    
    # Ensure list-type arguments are always lists (YAML may provide a string)
    list_args = ['fit_results_csv', 'gmm_filtered_csv', 'hdf5']
    for key in list_args:
        if key in merged_config and isinstance(merged_config[key], str):
            merged_config[key] = [merged_config[key]]
    
    return merged_config
