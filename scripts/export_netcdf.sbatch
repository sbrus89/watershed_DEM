#!/bin/bash
# Region-02 buffered NetCDF export on a Perlmutter CPU compute node (shared QOS).
# Resumable: up-to-date files (fingerprint) and plots are skipped on resubmit.
#   sbatch scripts/export_netcdf.sbatch          # from the repo dir
#SBATCH --job-name=nc_r02
#SBATCH --account=m4457
#SBATCH --qos=shared
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=04:00:00
#SBATCH --output=logs/nc_r02_%j.log

set -euo pipefail
cd /pscratch/sd/s/sbrus/DE_watershed_DEM
ENV=/global/cfs/cdirs/e3sm/sbrus/miniforge3/envs/de-dem
export PATH=$ENV/bin:$PATH
export PROJ_DATA=$($ENV/bin/python -c "import pyproj;print(pyproj.datadir.get_data_dir())")

echo "start $(date) on $(hostname)"
python scripts/export_netcdf.py all --nproc 8
echo "done $(date)"
