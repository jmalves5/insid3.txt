#!/usr/bin/env bash

#SBATCH --job-name=build_image
#SBATCH --nodelist=a256-t4-03
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --partition=prioritized
#SBATCH --time=08:00:00
#SBATCH --output=build_image.out
srun singularity -v  build --fakeroot pytorch22.04.sif pytorch22.04.def
