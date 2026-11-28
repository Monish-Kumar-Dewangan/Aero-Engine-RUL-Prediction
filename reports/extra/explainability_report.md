# Aero-Engine Sensor Explainability and Physical Verification

This study measures sensor group permutation importance on validation splits (strictly zero test-data leakage)
and audits the stability of sensor importance rankings across 5 random seeds (42, 101, 2024, 7, 999).

## Top Predictive Sensors by Subset (Mean Across 5 Seeds)

| sensor    | phm08_symbol   |   mean_rank |   std_rank |   top5_freq |   mean_importance | subset   |
|:----------|:---------------|------------:|-----------:|------------:|------------------:|:---------|
| sensor_11 | Ps30           |         1   |   0        |           1 |           10.1242 | FD001    |
| sensor_9  | Nc             |         2   |   0        |           1 |            6.5104 | FD001    |
| sensor_4  | T50            |         3.4 |   0.547723 |           1 |            3.7188 | FD001    |
| sensor_14 | NRc            |         3.6 |   0.547723 |           1 |            3.4142 | FD001    |
| sensor_12 | phi            |         5   |   0        |           1 |            2.5828 | FD001    |
| sensor_11 | Ps30           |         1   |   0        |           1 |           13.5238 | FD002    |
| sensor_15 | BPR            |         2   |   0        |           1 |            2.95   | FD002    |
| sensor_4  | T50            |         3.4 |   0.547723 |           1 |            2.3646 | FD002    |
| sensor_2  | T24            |         3.6 |   0.547723 |           1 |            2.3666 | FD002    |
| sensor_9  | Nc             |         5   |   0        |           1 |            1.9142 | FD002    |
| sensor_11 | Ps30           |         1   |   0        |           1 |           14.8976 | FD003    |
| sensor_9  | Nc             |         2.4 |   0.547723 |           1 |            5.2444 | FD003    |
| sensor_12 | phi            |         2.6 |   0.547723 |           1 |            4.976  | FD003    |
| sensor_4  | T50            |         4.4 |   0.547723 |           1 |            3.8754 | FD003    |
| sensor_14 | NRc            |         4.6 |   0.547723 |           1 |            3.9138 | FD003    |
| sensor_11 | Ps30           |         1   |   0        |           1 |            7.9866 | FD004    |
| sensor_4  | T50            |         2   |   0        |           1 |            4.8916 | FD004    |
| sensor_13 | NRf            |         3   |   0        |           1 |            4.307  | FD004    |
| sensor_14 | NRc            |         4   |   0        |           1 |            2.3744 | FD004    |

## Plain-Language Synthesis: Which Sensors Drive Predictions?

1. **Core Gas-Path Temperatures and Pressures Dominate**:
   Across all four subsets, degradation is primarily captured by a coherent cluster of core gas-path sensors:
   - **Sensor 11 (Ps30 - Static pressure at HPC outlet)**: Ranked **#1 (`mean_rank = 1.0`, `top5_freq = 1.0`) across all four subsets** (`FD001–FD004`).
   - **Sensor 4 (T50 - Total temperature at LPT outlet)**: Consistently top-5 across all subsets (`mean_rank` `3.4` in `FD001` & `FD002`, `4.4` in `FD003`, and `2.0` in `FD004`; `top5_freq = 1.0`).
   - **Sensor 9 (Nc - Physical core speed)** and **Sensor 14 (NRc - Corrected core speed)**: Rank top-5 on `FD001–FD003` (`sensor_9` `mean_rank` `2.0–5.0`, `FD004` `5.6` with `top5_freq = 0.6`; `sensor_14` top-5 on `FD001`/`FD003`/`FD004`, `6.2` on `FD002`).
   - **Sensor 12 (phi - Fuel-to-Ps30 ratio)**, **Sensor 15 (BPR)**, and **Sensor 13 (NRf)**: `sensor_12` ranks top-5 on single-condition subsets (`FD001` `5.0`, `FD003` `2.6`), `sensor_15` ranks `#2` (`2.0`) on `FD002`, and `sensor_13` ranks `#3` (`3.0`) on multi-fault `FD004`. (`sensor_7` `P30` ranks `6.8–12.6`, outside the top 5.)

2. **Ranking Stability Across Random Seeds**:
   - Across all 5 seeds (`42, 101, 2024, 7, 999`), `sensor_11` (`Ps30`) and `sensor_4` (`T50`) remain **100% (`1.0`) in the top 5** across every subset (`FD001–FD004`).
   - Operating regimes and fault modes shift secondary drivers: `sensor_15` (`BPR`, `top5_freq = 1.0` in `FD002`) and `sensor_13` (`NRf`, `top5_freq = 1.0` in `FD004`) emerge stably under multi-condition and two-fault regimes.

3. **Physical Trace to the PHM08 Damage Propagation Paper (Saxena et al., 2008)**:
   All physical references trace strictly to statements and tables in *Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation* (Saxena, Goebel, Simon, Eklund, PHM08):
   - **HPC Degradation Mechanism (Section VI.C.4 & Section III.B)**: The paper explicitly states that challenge data was produced by 'modifying flow and efficiencies of the HPC module from initial settings to values corresponding to failure threshold' (Section VI.C.4).
   - **Sensor Signatures of HPC Wear (Figure 3 & Figure 4)**: The paper demonstrates that High-Pressure Compressor (HPC) efficiency and flow losses directly reduce the HPC stall margin and increase the Exhaust Gas Temperature (EGT / T48) and downstream LPT temperatures (T50 / sensor 4).
   - **Sensors 11 & 7 (Ps30 & P30)**: Directly monitor static and total pressure at the exit of the degraded High-Pressure Compressor module (Table 2), explaining why they provide the earliest and cleanest degradation signal.
   - **Sensors Dropped by Preprocessing**: Sensors 1, 5, 18, and 19 (T2: fan inlet temp, P2: fan inlet pressure, Nf_dmd: demanded fan speed, PCNfR_dmd: demanded corrected fan speed) have near-zero variance within operating regimes because they represent ambient inlet boundaries or fixed closed-loop controller setpoints (Table 2), fully explaining why the preprocessor automatically filters them out.