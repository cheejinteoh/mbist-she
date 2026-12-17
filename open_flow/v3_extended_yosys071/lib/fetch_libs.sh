#!/bin/sh
# Download the open standard-cell and SRAM Liberty files used by the open flow into this folder and verify them.
# Source: The-OpenROAD-Project/OpenROAD-flow-scripts, flow/platforms/<platform>/lib/ (licenses: see each platform).
# The files are not redistributed with the supplementary material. Usage: cd lib && sh fetch_libs.sh
set -e
B=https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/master/flow/platforms
get() { echo "$2"; curl -sSfL -o "$2" "$B/$1" || { echo "download failed: $1"; exit 1; }; }
get nangate45/lib/NangateOpenCellLibrary_typical.lib nangate45.lib
get sky130hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib sky130hd.lib
get ihp-sg13g2/lib/sg13g2_stdcell_typ_1p20V_25C.lib ihp130.lib
get gf180/lib/gf180mcu_fd_sc_mcu9t5v0__tt_025C_5v00.lib.gz gf180.lib.gz && gunzip -f gf180.lib.gz
get asap7/lib/NLDM/asap7sc7p5t_SEQ_RVT_TT_nldm_220123.lib asap7_SEQ_RVT_TT_nldm_220123.lib
for f in SIMPLE_RVT_TT_nldm_211120 INVBUF_RVT_TT_nldm_220122 AO_RVT_TT_nldm_211120 OA_RVT_TT_nldm_211120; do
  get asap7/lib/NLDM/asap7sc7p5t_${f}.lib.gz asap7_${f}.lib.gz && gunzip -f asap7_${f}.lib.gz; done
for m in 1024x16_c2 1024x64_c2 2048x64_c2 256x48_c2 256x64_c2 4096x8_c3 512x64_c2 64x64_c2; do
  get ihp-sg13g2/lib/RM_IHPSG13_1P_${m}_bm_bist_typ_1p20V_25C.lib RM_IHPSG13_1P_${m}.lib; done
# process corners (multicorner study, gen_mcmm.py)
get ihp-sg13g2/lib/sg13g2_stdcell_slow_1p08V_125C.lib ihp130_slow.lib
get ihp-sg13g2/lib/sg13g2_stdcell_fast_1p32V_m40C.lib ihp130_fast.lib
get gf180/lib/gf180mcu_fd_sc_mcu9t5v0__ss_125C_4v50.lib.gz gf180_ss.lib.gz && gunzip -f gf180_ss.lib.gz
get gf180/lib/gf180mcu_fd_sc_mcu9t5v0__ff_n40C_5v50.lib.gz gf180_ff.lib.gz && gunzip -f gf180_ff.lib.gz
echo "verifying"; shasum -a 256 -c SHA256SUMS
