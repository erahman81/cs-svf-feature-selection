# CS-SVF: code and results

Code and results for the manuscript "CS-SVF: Stable self-sizing Shapley feature selection for multi-class data". It holds the
experiment code, the fixed fold assignments, seeds, dataset metadata and preprocessing configuration; per-fold
results are in the Zenodo archive below, and those of the BorutaShap comparison are in this repository.
User names, machine names and absolute paths were replaced by placeholders such as `<user>` or `<workdir>`;
no result value was changed.

## Layout

| Part | Contents |
|---|---|
| this repository | The code. `cssvf/` method and baselines, `run.py`, `scripts/` (runners, seeds, queue launchers), `analysis/` (every analysis script and its tracked output, including `analysis/numbers/` and `analysis/review_2026_11_18/`), `analysis_final_v2/` (main analysis tables), `results_borutashap_2026_12_28/` (per-fold results of the BorutaShap comparison), `figures/` (the current manuscript's figures are in `figures/current/`), `splits/` (fixed outer folds), `data_meta/` (dataset table and cleaning metadata), `tests/`, `requirements.txt`. |
| results archive (Zenodo: https://doi.org/10.5281/zenodo.24743892) | Per-fold outputs that are too large for version control: `results_full/` (22-dataset benchmark: per-fold result CSVs and selected subsets per selector), `results/` (pilot runs and `synthetic/` studies after the collision-free seed rerun), `results_fixedk/` (fixed-k stability check), `results_retiming/` (isolated re-timing, Table 11), `results_powershap_shap045/` (Powershap rerun under SHAP 0.45.1), `results_audit/` (per-instance predictions for the duplicate-row analysis, S11), `results_review_2026_11_18/` (ablation A9 and the review checks). |

To reproduce analyses, unpack the `results/` folder of the results archive into this repository, so that
`results_full/`, `results/` and the others sit beside `run.py`.

## Versions

- Method frozen at tag `frozen-2026-10-21` (Oct 21, 2026); the selector code (`cssvf/selectors/`) and `run.py` are
  unchanged since. `cssvf/datasets.py` gained cleaning rule 5 (target-leakage columns) on Oct 24, after the
  benchmark had run (manuscript Section 5.1); it affects only cardiotocography.
- The manuscript number check in `analysis/numbers/out_v15/` passed on manuscript version v15 (v15 differs from v14,
  `out_v14/`, only in the release sentence of Section 5.8 that gives the repository and results links). It predates the
  BorutaShap comparison and does not cover its numbers.
- Environments: main environment pinned in `requirements.txt` and locked in `analysis/audit/lock/cs-svf_pip_freeze.txt`
  (Python 3.11, scikit-learn 1.9.1, XGBoost 3.2.0, SHAP 0.51.0, statsmodels 0.15.0, Shap-select 0.1.2);
  Powershap environment locked in `analysis/audit/lock/ps045_pip_freeze.txt` (Powershap 0.1.0.1, SHAP 0.45.1).

## BorutaShap comparison (December 2026)

`scripts/run_borutashap.py` runs BorutaShap 1.0.17 on the 22 datasets and the main synthetic design, plus a check
against BorutaPy. The selection itself (`scripts/borutashap_worker.py`) runs in a separate environment, pinned in
`scripts/borutashap_requirements.txt`; everything else uses the main environment. The run itself needs the
`results_full/` folder of the results archive for the BorutaPy check only. 

| Path | Contents |
|---|---|
| `results_borutashap_2026_12_28/<OpenML id>/borutashap__<classifier>.csv` | main arm: CS-SVF's surrogate inside BorutaShap; 22 datasets x 10 folds x 3 classifiers, all finished |
| `results_borutashap_2026_12_28/<OpenML id>/borutashap_rf__<classifier>.csv` | the package with its default random forest; folds over the one-hour limit have status `did_not_finish` (17 of 22 datasets finished) |
| `results_borutashap_2026_12_28/synthetic/borutashap_main.csv` | 360 cells of the synthetic main design |
| `results_borutashap_2026_12_28/borutapy_check/` | fold 0:0 agreement of BorutaPy with the stored Boruta subsets |
| `analysis/borutashap_2026_12_28/` | summary scripts and their output (`out/`) |

To rebuild the summaries (they also read the CS-SVF rows, so unpack the results archive first):

```
python analysis/borutashap_2026_12_28/borutashap_summary.py . . openml_cache analysis/borutashap_2026_12_28/out
python analysis/borutashap_2026_12_28/borutashap_summary.py . . openml_cache analysis/borutashap_2026_12_28/out borutashap_rf
python analysis/borutashap_2026_12_28/effect_rope.py analysis/final_v2/effect_sizes.py analysis/final_v2/final_analysis_v2.py analysis/borutashap_2026_12_28/out
python analysis/borutashap_2026_12_28/borutashap_rf_extra.py analysis/borutashap_2026_12_28/out
python analysis/borutashap_2026_12_28/borutashap_synthetic.py
```

## Data

Raw datasets are not included. Fetch them from OpenML by id (`data_meta/dataset_table.csv`, column `openml_id` and
`version`); `cssvf/datasets.py` downloads and cleans them. The files of the cache used for the paper had these
SHA-256 checksums, so a fetched copy can be checked:

| Cache file | Bytes | SHA-256 |
|---|---|---|
| `org/openml/www/datasets/1106/dataset_1106.pkl.py3` | 24,977,386 | `c29b0d75e04ba4cafc3aa35251adb312d44fad01ff93b09858602b9954d900b6` |
| `org/openml/www/datasets/1106/dataset_1106.pq` | 24,658,479 | `6bb3ba39a34822f6c605dd5ec1a1a77b8c17eb7915020b92ee8a0f8f8a61981b` |
| `org/openml/www/datasets/1106/description.xml` | 1,523 | `3853d090e296f43ae4175215f29a53ac3e1af009e89090791fec5b227cfa4308` |
| `org/openml/www/datasets/1106/features.xml` | 5,956,425 | `35f66a70b91a2d98084379bb303b2656b081baaf2190e2525498674cac2d4977` |
| `org/openml/www/datasets/1106/features.xml.pkl` | 906,398 | `1501b184fcc2c41484c93300b8b416ed4ee0e8da5f69b29a7e02c7253462d123` |
| `org/openml/www/datasets/1106/qualities.xml` | 15,167 | `7954c756bd1d6267c2136606cc140fc56628b0aafddfdbfe90390a5e48416eb9` |
| `org/openml/www/datasets/1106/qualities.xml.pkl` | 3,646 | `1c570a4eb79b534b9fc497b53c121ac9979eec2de9061f943cdcd2893792e6b8` |
| `org/openml/www/datasets/1113/dataset_1113.pkl.py3` | 96,834,252 | `a5e1d22d6a440fb2d78a4229db9ba17f116fc205891a546ab4c012d2b445d7c1` |
| `org/openml/www/datasets/1113/dataset_1113.pq` | 1,708,957 | `33b4f52a29976be8cffc5e6d12775455631c6f7445761f78db1cf947605c5458` |
| `org/openml/www/datasets/1113/description.xml` | 9,554 | `925bf20fb13d68690b98ad99600334409aeeac1566893f596c6962b92a0907f3` |
| `org/openml/www/datasets/1113/features.xml` | 22,116 | `dc98408cc245b903b1ac430e2cb3439b7d4edbecd1f351fcf4861feaa22718c2` |
| `org/openml/www/datasets/1113/features.xml.pkl` | 3,485 | `19d79e35d8179c6d05fcdaa31d59b7109727888bcb767d1beedb6927f4506a88` |
| `org/openml/www/datasets/1113/qualities.xml` | 15,553 | `419f62674259fdec0065b9acfa20f9c798b94c6baac61606fecc42e5b9749d2f` |
| `org/openml/www/datasets/1113/qualities.xml.pkl` | 3,646 | `08d1522613003f723ab446e141cc6af0ccc605970d60bb6e5aee462229ce18bc` |
| `org/openml/www/datasets/1466/dataset_1466.pkl.py3` | 183,010 | `f5b848fea691ca6f6ed604e64e0888adbfed728a68b2157bdffc3802d7f7e195` |
| `org/openml/www/datasets/1466/dataset_1466.pq` | 73,145 | `0179e4e792ccdb3f883d879e9ab4fd5a511fdbe5913653b3f2ee067b2a1bdbfa` |
| `org/openml/www/datasets/1466/description.xml` | 3,164 | `792ca3c18b8d1a5ee6b31536ae58768a30b92165eb8981386250568f3c170f3d` |
| `org/openml/www/datasets/1466/features.xml` | 13,545 | `eec012758a7a7c65770ab4ccaa7aa9e686730718e117d787bd69d3da1b343ea8` |
| `org/openml/www/datasets/1466/features.xml.pkl` | 1,829 | `dafab67f3ca9774b5a2923c617021d2da6dd20aec047ca33d9a02784c6e57b99` |
| `org/openml/www/datasets/1466/qualities.xml` | 14,854 | `a02bf7f454df823fb9a01c9d02cafd97e0e875d30d30275a1c7da1f34eb1fa16` |
| `org/openml/www/datasets/1466/qualities.xml.pkl` | 3,646 | `81aa9220d422268a3f82cade9da428dec4d90ead14c09764788a47b094e89383` |
| `org/openml/www/datasets/1475/dataset_1475.pkl.py3` | 2,504,391 | `547aab24de3a5fbff8b32c5385c24dbff68375b90dfedd0d504ad4c96ad35c9a` |
| `org/openml/www/datasets/1475/dataset_1475.pq` | 951,995 | `ab9dbb6a5eb95e1fe632244cbe7e71e91d6b7eaf2c4a524da999c5633664a73e` |
| `org/openml/www/datasets/1475/description.xml` | 2,238 | `da258194fa11de5aac65da0991876d831a299d16765e74cfe7bf1311ba3ba1b9` |
| `org/openml/www/datasets/1475/features.xml` | 19,096 | `3635dd68a4496d46853ff1a05f7526794941f57fbc7af0b376d3a609ce022258` |
| `org/openml/www/datasets/1475/features.xml.pkl` | 2,548 | `b23f086df9aa033a972bf6ddf1b1c21e7bce1bbb7f1a2b66c8b9cd9df3390c01` |
| `org/openml/www/datasets/1475/qualities.xml` | 15,142 | `4855000d171afa18eb63d74e7f332cce48d579861bbfcda3e71a50e71bf28344` |
| `org/openml/www/datasets/1475/qualities.xml.pkl` | 3,646 | `6107c7c00b3ab87bef32d7d82ce1e7582881c61cdcaa0ef162308c9ea9718757` |
| `org/openml/www/datasets/1476/dataset_1476.pkl.py3` | 14,261,323 | `c1b568afd24adfaad940cbe0aa72f1559cc172bb8b54ee77153dc982b5c06a9f` |
| `org/openml/www/datasets/1476/dataset_1476.pq` | 17,189,139 | `0a5b123e8e3fc616269aa53132037eabc1119b5421e7698fb26672f2fdad7586` |
| `org/openml/www/datasets/1476/description.xml` | 6,790 | `f6a46905cf568576614df62da4d66b4c632c1bb0c46cdff665d844c27de5f48e` |
| `org/openml/www/datasets/1476/features.xml` | 46,874 | `110f6231fdfd2bd4fab544045153006cf3790a011ec0f7549b4eeba61917be16` |
| `org/openml/www/datasets/1476/features.xml.pkl` | 6,119 | `053de2cc2158b0ee8c82b3602d37b543bdd032c2427f51b5dcaa4de9c5794b8b` |
| `org/openml/www/datasets/1476/qualities.xml` | 15,180 | `f4248f41cf00990ba1a60d92e08cd52ae86dffeb410dbbdc76a8db9c7276cff0` |
| `org/openml/www/datasets/1476/qualities.xml.pkl` | 3,646 | `284221f1614a9aec61467aafb81849f718f7b2cb2610ce2d1fdbb905b5c4f4e9` |
| `org/openml/www/datasets/1515/dataset_1515.pkl.py3` | 5,105,937 | `a312ac781c8d2b12240799efd146c0080ef909556f00192ebdd28297e803f68f` |
| `org/openml/www/datasets/1515/dataset_1515.pq` | 1,391,959 | `3beb1c6b8c7e846dd24094c7f6dff5d8054fb0c993009237e2cd66290ec06b4a` |
| `org/openml/www/datasets/1515/description.xml` | 3,762 | `8b632533177fb8b6e40c4356974136c4ea57f47524893965c9e07ebb26066141` |
| `org/openml/www/datasets/1515/features.xml` | 472,479 | `3580240c736a5803164608abe07b0191522fc515d88b83bdd61a03b8f288ca0e` |
| `org/openml/www/datasets/1515/features.xml.pkl` | 63,663 | `af53c810b556a0a4cbdc48790c4ff4db3de087d4c3fa96837bba5126bfc115b1` |
| `org/openml/www/datasets/1515/qualities.xml` | 15,133 | `99d6a102b81a72f710c8f98e180849ddb9b73db780228a5241b124ecaf5a219b` |
| `org/openml/www/datasets/1515/qualities.xml.pkl` | 3,646 | `8f7fe3cb50dced249d8494e2bcbac2ce0d3c5795e2b8907688f8565e37a30e09` |
| `org/openml/www/datasets/1596/dataset_1596.pkl.py3` | 56,372,183 | `1aa1951f3f036d7105cc3af5b6fae6dfb4befe409e8bd57be98ffe7373b1acc2` |
| `org/openml/www/datasets/1596/dataset_1596.pq` | 7,132,195 | `93f923a6c2d649e22c6a8cb94ca9590ecfe47b30435527c3a1195079dd55790b` |
| `org/openml/www/datasets/1596/description.xml` | 5,471 | `9e9709d5a5fe1b3cb35b732597218e7e66fa02055cabc5956dd9e40ec49a4a9b` |
| `org/openml/www/datasets/1596/features.xml` | 25,333 | `2de3f9f28351f34b88d778ffa02a9dd8109eabe4338c2f17ced3fed211909ad1` |
| `org/openml/www/datasets/1596/features.xml.pkl` | 3,529 | `36c7393da8e7985135a2f600f68670eb29ef4780d266b228069593e99504dc9d` |
| `org/openml/www/datasets/1596/qualities.xml` | 15,577 | `d40b99ea5413e1ae67c32f03d6c3cf4e656e6d94f92c3d46ca6f3ecb467aab9a` |
| `org/openml/www/datasets/1596/qualities.xml.pkl` | 3,646 | `5b4b5fdcb4cb5172819fe62fc5eb2e6f8c7f9f56b0511ea890e9d1cdc1036c2f` |
| `org/openml/www/datasets/181/dataset_181.pkl.py3` | 97,931 | `89049184ec211aa5c9416cd121b9f6ac209e38828840a125c53838d951ea75c7` |
| `org/openml/www/datasets/181/dataset_181.pq` | 17,200 | `60b85792a14915f53c2e059e90c14259b2fee2c509afaa04ed2d19e6d390a7fb` |
| `org/openml/www/datasets/181/description.xml` | 1,248 | `93e464b47990055f3769b698be00647d10cc67dcee527110b823afe8fdac5714` |
| `org/openml/www/datasets/181/features.xml` | 3,875 | `094868a308cc5c7758af09cc319c7403a469b26747db122d0f637f35a38d4797` |
| `org/openml/www/datasets/181/features.xml.pkl` | 636 | `87e7db35fc4890e016be4b00eba8d82781fdd31fdb88f94f182504c278776eeb` |
| `org/openml/www/datasets/181/qualities.xml` | 15,182 | `a0d96956ebfcc061133c5a4a672e7a1a373fb24a99ae90f7c9604bdf5d789e29` |
| `org/openml/www/datasets/181/qualities.xml.pkl` | 3,646 | `774bf58b38c87d197566b08ba7ca5517a46ac879ae2a47a50ed61c83385ad31f` |
| `org/openml/www/datasets/182/dataset_182.pkl.py3` | 1,860,399 | `b792629848f58876c0e98e03c41e53b87055d9dfb90c2744dfe6c5436cff3621` |
| `org/openml/www/datasets/182/dataset_182.pq` | 245,879 | `ec067ed842eab703200e3531fb5a490c081e656c13837a7bfbfa828bc7e34e17` |
| `org/openml/www/datasets/182/description.xml` | 4,280 | `afab600f3da305d131ce4a7658b232bf164a169c7a228e79214c1e87674310dd` |
| `org/openml/www/datasets/182/features.xml` | 13,834 | `9a2c7ce8bc409bb8fd87237a74e2c38ca84204e6b8aa4885836e08f4604cc16b` |
| `org/openml/www/datasets/182/features.xml.pkl` | 1,996 | `19f0da8baff4e01dd67fcff6e1980296202958b02f0447949df83375ac7e316d` |
| `org/openml/www/datasets/182/qualities.xml` | 15,199 | `f5bf870e1965752ba7ee0c02532bb89eb487c242fd19a6dbfa9e85e48551ddd3` |
| `org/openml/www/datasets/182/qualities.xml.pkl` | 3,646 | `a80c012d473332dc49ddffec3ee528b8dceea6cc71814305779e3542dc3c24f2` |
| `org/openml/www/datasets/2/dataset_2.pkl.py3` | 82,423 | `b3227ca763a68cfbdfb10d83f5704d09a2dd20d988ceb5994eccddaacd9f5070` |
| `org/openml/www/datasets/2/dataset_2.pq` | 34,973 | `3d60f15c5843ecf8db9a1c1ce325f90428636f5f6a0ad85313fb055f2466ff7f` |
| `org/openml/www/datasets/2/description.xml` | 4,272 | `f5051d302307e1d73e00deb03a01bbd5b44d2d37e4fd9005cb87dff6f32e0d2d` |
| `org/openml/www/datasets/2/features.xml` | 18,492 | `fd9a82b501bb8256a88e0a808df05247b6e8f966289b4183f2f128149b7ad531` |
| `org/openml/www/datasets/2/features.xml.pkl` | 2,442 | `c3149da0e1bb2d9301e50e218faad6abbb07d83f57de0df70a0d23fdef99c70d` |
| `org/openml/www/datasets/2/qualities.xml` | 15,537 | `66dcbaa3b8b493c147ba04709046f0871ef9baaf849f06c1d3f4369fa7f3d1f4` |
| `org/openml/www/datasets/2/qualities.xml.pkl` | 3,646 | `f41fdca24f05d9c4e3e6a845c4e02cf3284a7b5ee78a789cde056801537323ea` |
| `org/openml/www/datasets/30/dataset_30.pkl.py3` | 444,933 | `93d21b426c20a380196684995125fe5bf60ed0405cfec47831cb218c64c3226d` |
| `org/openml/www/datasets/30/dataset_30.pq` | 116,249 | `e5ab93e18918ad73e5cee057ff953e5045a45308812ed8c15e3e70e8967ec012` |
| `org/openml/www/datasets/30/description.xml` | 5,919 | `8268b9a5f3a7d52cad22e7db7ffee2b3d6604f1ab71356d86d85bb8ef9ae3d19` |
| `org/openml/www/datasets/30/features.xml` | 4,327 | `f175d47fc566dbff2ed323a06698a420c9d52c868fd772d7d1ef596b10135de3` |
| `org/openml/www/datasets/30/features.xml.pkl` | 701 | `f69ed01f23e3fae4e6e4138c96fddddb761ebea5466e073291f947748d22c2b1` |
| `org/openml/www/datasets/30/qualities.xml` | 15,163 | `1bc1d757bcd28229bcd2ab5f34464bd601c86fdcbe05e410b3ad52edf74dc321` |
| `org/openml/www/datasets/30/qualities.xml.pkl` | 3,646 | `d14f860d38d91692aee7ba8598d473a17b95e67e131af3305701151bce815762` |
| `org/openml/www/datasets/35/dataset_35.pkl.py3` | 26,330 | `16ab6853d9fe712bcea7cb6ade0d0261ac7496db48d5a316d7c59ac3ca16c5c1` |
| `org/openml/www/datasets/35/dataset_35.pq` | 32,827 | `4e48377df514202deb5e5b7348a0685936e5d8a3d5f0d8e25bc6da5d0401fc8a` |
| `org/openml/www/datasets/35/description.xml` | 6,600 | `332c69865c6aa8045f20a4d0430fa075dd712e09c8cdd6af6cf80d2f6f464aea` |
| `org/openml/www/datasets/35/features.xml` | 20,276 | `7a1fd2823aa4a227574f07fff6ec433827373022b257fb7fe2a804aba5524574` |
| `org/openml/www/datasets/35/features.xml.pkl` | 2,717 | `871b9cf7140d306fd816cf3a80437ed46dc0edf63465443f27b94055b2aeddfa` |
| `org/openml/www/datasets/35/qualities.xml` | 15,635 | `34e875685a48ca6b5bd6c1073aa8c29d748554c1cf16eb543cdbcee4440a5413` |
| `org/openml/www/datasets/35/qualities.xml.pkl` | 3,646 | `cd974dc669f0c11a6c7e643fb8883d43016c7fe553e9c2baf60f70fa0a617ead` |
| `org/openml/www/datasets/39/dataset_39.pkl.py3` | 20,532 | `2e73c4495b544e5e0a6f2a0fa1b5a52ac8a19404ca506144c4ed839b9d2dbac9` |
| `org/openml/www/datasets/39/dataset_39.pq` | 9,396 | `9c39a9d3a6850c89b71bfa04292588cc3ae07b0fa8513fd83b1c1747a8c7774a` |
| `org/openml/www/datasets/39/description.xml` | 4,936 | `54285c1259e6eb86ae909db35f6df33b91f57537f31d566af194ca50091eace0` |
| `org/openml/www/datasets/39/features.xml` | 3,385 | `a2df00de820c7642683e41b438c628330189ea7af44dc306464751b6d024b11a` |
| `org/openml/www/datasets/39/features.xml.pkl` | 555 | `6acd1b7057491e73507a82ce0e6260b55bdea50f5028af083679212adb97c1a9` |
| `org/openml/www/datasets/39/qualities.xml` | 15,160 | `94d0c902b5b551f016ea918cbbd3ca825d5995f439c103db21493b7b54a39219` |
| `org/openml/www/datasets/39/qualities.xml.pkl` | 3,646 | `e455fec7596e454c96b22b1f31d8ab4da3b3155b5791a7d85c8f7ccac81f4915` |
| `org/openml/www/datasets/40498/dataset_40498.pkl.py3` | 437,340 | `ebfaae2d757fbfa47de6387c5f5fd8e190b8f9d279ea9bcca8095fd97595acc6` |
| `org/openml/www/datasets/40498/dataset_40498.pq` | 75,844 | `b9532451c26ce6e7825aa03e7bd12f58a6f19a096e1f9d062accdd7758a54cd5` |
| `org/openml/www/datasets/40498/description.xml` | 4,631 | `efb2dabe7ce66a9a83a34abc4f4e2390d1464ccffaa39514e1eaf3d66473a8e1` |
| `org/openml/www/datasets/40498/features.xml` | 4,748 | `f9b009f7ca8559a4940e4d85a1cfce6c3c3c3000a00de119d304f044fce1a51b` |
| `org/openml/www/datasets/40498/features.xml.pkl` | 712 | `1710a5b2a414ce34784569543b5ad0ce4a83e3b3cd04c5081cbd5d9bd558fe92` |
| `org/openml/www/datasets/40498/qualities.xml` | 8,683 | `dc125241a53517339605adf965f71e76c52d1db5232e0f8ca04eea3ed8323cce` |
| `org/openml/www/datasets/40498/qualities.xml.pkl` | 2,245 | `541c26c977c0f1827d2dde011476e727b1a50329f05f1ec56a3feabe5df43465` |
| `org/openml/www/datasets/40670/dataset_40670.pkl.py3` | 621,557 | `e057fedeae79202e4f3b0041c8b3c04fb7fce391a023bf64c3bc768657e6b94f` |
| `org/openml/www/datasets/40670/dataset_40670.pq` | 203,450 | `46e300afe9f71214b396f69de08a8e6c1e6b4f5b84b2f2090e6ea7042aabca05` |
| `org/openml/www/datasets/40670/description.xml` | 2,908 | `18d9283c2a098c27dceabf96e911fea72a7e756ed3669869d573ca3f98c5271f` |
| `org/openml/www/datasets/40670/features.xml` | 84,260 | `3b41381c34931f141f5065eb12d3e3283551fb28fdb04ddccaa2a4fe7787d6d7` |
| `org/openml/www/datasets/40670/features.xml.pkl` | 9,811 | `3ca9262817de31aed45f2de8205222cbb7bce3e2ea31d330e267a7c2680cdb63` |
| `org/openml/www/datasets/40670/qualities.xml` | 8,416 | `090310ab229fb60805ec10c222f64352fcce4ccfefbe683349a7c43af3220158` |
| `org/openml/www/datasets/40670/qualities.xml.pkl` | 2,245 | `b4e9bc2c8a3ae891026408ae579e5e27a7239baa2fac7f5eda96979565aea629` |
| `org/openml/www/datasets/40672/dataset_40672.pkl.py3` | 5,156,445 | `03af515881c6c4b3eab683521cd161ca6b6700aa17e0250cb0558886dbb6cb77` |
| `org/openml/www/datasets/40672/dataset_40672.pq` | 821,040 | `c9730d760a58cd6073b856061ee07ee91766f8c4e2c671c3be9a3446f085e8e8` |
| `org/openml/www/datasets/40672/description.xml` | 1,252 | `7c4c8aa123377fecad6fa66d2a77c3ed92957b0f8ddf869ca6b20a2fad3a695f` |
| `org/openml/www/datasets/40672/features.xml` | 16,611 | `011889c59495c6d2618087aeb89e4300d9e24abcbf4430851ad0928d305dc2ec` |
| `org/openml/www/datasets/40672/features.xml.pkl` | 2,274 | `5ceff33f3ab32d8e85adcca5b63eda85a038f15a47490eaec437becbb0df62b4` |
| `org/openml/www/datasets/40672/qualities.xml` | 9,082 | `74d622868ced4f13ab2e7b1cd16d4e14040428a4fe55cbe4fdb3fa055c44540f` |
| `org/openml/www/datasets/40672/qualities.xml.pkl` | 2,245 | `a1ceaae8cfcaa110f85ed269f9c34d4c884babc9555ddf330eeb9f40d77531bd` |
| `org/openml/www/datasets/40682/dataset_40682.pkl.py3` | 8,648 | `8c7034a7fd4abb7da8624b47aa389d3e3013539efbc825735a13a1e72ffe08a3` |
| `org/openml/www/datasets/40682/dataset_40682.pq` | 6,960 | `0127438c51c33dbdd7ca3d87f519a9c43dca21a72e68e4edd522d8e680ad03d2` |
| `org/openml/www/datasets/40682/description.xml` | 1,084 | `7217215de83e0488111a995b31d097ce8419c8f314d177724738071c6dd3deb8` |
| `org/openml/www/datasets/40682/features.xml` | 2,383 | `b91e9162938e77049a11d75f821aff0e2a2b3b140fa4edb9b44730eb14d4a4dd` |
| `org/openml/www/datasets/40682/features.xml.pkl` | 415 | `23e9d35aaba749f1955a3dacf41ab4f7a186838c6e153dddadf95ceb6c8555e9` |
| `org/openml/www/datasets/40682/qualities.xml` | 8,668 | `cb48d47d096dc5310c74e7c97656f77fa4440526ee783317ac6a14d9a0663c5a` |
| `org/openml/www/datasets/40682/qualities.xml.pkl` | 2,245 | `ebff27700e32ca39ffcc5f0d1b8e94ddf4997ffd659c973387a0048d85bd51fd` |
| `org/openml/www/datasets/40685/dataset_40685.pkl.py3` | 3,423,576 | `2deb74cbe6e890d5a1afa2b1da383e3892c2466d48a97ce23485ce08c98e60d5` |
| `org/openml/www/datasets/40685/dataset_40685.pq` | 448,552 | `33333d8b51b71abe7f4bf469109ca7e25a533f9746f1c501ff7007cd54ec4de7` |
| `org/openml/www/datasets/40685/description.xml` | 2,135 | `dbc9d39fa2cc731a298413c810a1aff2363115a1583289b17e9b8c5968fb6b38` |
| `org/openml/www/datasets/40685/features.xml` | 4,028 | `eb2c2f0c362fa03d6c38699f135305843adc46019751df37c5fa0435fb80b70c` |
| `org/openml/www/datasets/40685/features.xml.pkl` | 620 | `ae1694dbdb39694be4f58f9e067f53f7e3bef0b882bcb162d34a60b1aa54eb04` |
| `org/openml/www/datasets/40685/qualities.xml` | 8,648 | `7c58b24aa88d9c3eee9c41af59f49e064c4fea1f7cfc2afc04005bc978a0baf7` |
| `org/openml/www/datasets/40685/qualities.xml.pkl` | 2,245 | `f797bd7a0abab2602e9c61570f39ea964883077be37078287fbb46e823339916` |
| `org/openml/www/datasets/40691/dataset_40691.pkl.py3` | 143,926 | `081c0d7ee6e14d5bcd7c12daca726bcadb3c0926ea21be933315cbec683ae69d` |
| `org/openml/www/datasets/40691/dataset_40691.pq` | 34,390 | `d9c2bc8bf6e28ba041671b82cdf881722e4979df67956778bee5e5084a5bd3ba` |
| `org/openml/www/datasets/40691/description.xml` | 990 | `162d674c4f1abffec19d1af77fabe64e08eaa9f3c28a5363c1b2f2a4d719c116` |
| `org/openml/www/datasets/40691/features.xml` | 4,799 | `d0f7f1d60b939a6b712cfa951be1f1d28eb89e366f49e69096f2b85ae680af16` |
| `org/openml/www/datasets/40691/features.xml.pkl` | 811 | `cdf2bac0ea78e7d4d83b494ceb93c562a6cc607fa4dab1879da1ed22a08b6a11` |
| `org/openml/www/datasets/40691/qualities.xml` | 8,676 | `a9758f629e58268368258166cd6564eefc3bae33f883f0b1b96ce6c4346b9e4b` |
| `org/openml/www/datasets/40691/qualities.xml.pkl` | 2,245 | `615ce64e4d19f7438becae1f9bd5014509fa60e4564a4e699620038d8c1653b9` |
| `org/openml/www/datasets/40707/dataset_40707.pkl.py3` | 147,015 | `f1eab6f0dcacf6b213b3aaa518482dd07856821b93f7c150c662fe3ac7aa8a9f` |
| `org/openml/www/datasets/40707/dataset_40707.pq` | 57,490 | `506c8e2cfa8128c426e5d47743eeae50dcd1c89f5a1ce09c46bd5f6a9fa447d9` |
| `org/openml/www/datasets/40707/description.xml` | 1,011 | `b4c6879f251be6cb091d84a7944581fe999fc25e59c49971888564b7d682d5ca` |
| `org/openml/www/datasets/40707/features.xml` | 13,714 | `c9163652e170d9e58a0d20d655ac7d05f6902fbf5d4c40038a9d63bd78460f5e` |
| `org/openml/www/datasets/40707/features.xml.pkl` | 1,889 | `e0658baa09a3cbb0d32fbdef68e2ff2d7681c2f19274ad8d214c3f70a4744e7b` |
| `org/openml/www/datasets/40707/qualities.xml` | 9,042 | `0cc6339396237e2ad7e84a1213ce07c6efec0afebbfaa470b0f7bfde5ab376d6` |
| `org/openml/www/datasets/40707/qualities.xml.pkl` | 2,245 | `9d097c5bdcc15d73588ec0c3dc4b87e357f18de678e0b4cd66cb1ad7a7e95e17` |
| `org/openml/www/datasets/5/dataset_5.pkl.py3` | 556,042 | `10d305440e83a963f053b7040277da73c0e6c72e652abab0719b8ae9c64acc86` |
| `org/openml/www/datasets/5/dataset_5.pq` | 320,172 | `80b415846a96b72373ecca90855ab55b97449828e64f96d5cc2980eab7f8c7d0` |
| `org/openml/www/datasets/5/description.xml` | 6,712 | `f61a42cbbf33ef6412b83556294ff18159600855ce5bb323d59895b11ca1828d` |
| `org/openml/www/datasets/5/features.xml` | 112,649 | `ec5c45a4eef14611419d0f276b5189c39a48bb98c0df55308d0e646d141d5233` |
| `org/openml/www/datasets/5/features.xml.pkl` | 16,816 | `a621ffb888f69772ba752ba42df9ac2d2d9ffc713c542bcff638b0947afee93b` |
| `org/openml/www/datasets/5/qualities.xml` | 15,584 | `1f56067bf1a09c2809b69fd12a7c38e5cd12f8280479748ee78ff75d7ac9e09a` |
| `org/openml/www/datasets/5/qualities.xml.pkl` | 3,646 | `5babf53399dd8c9d0271c3e412b6084f6c7227af76ef8b61415e0e627c14b0e6` |
| `org/openml/www/datasets/6/dataset_6.pkl.py3` | 2,581,759 | `af6f9718c8fe5f4382b417d083c7ee75e967b9d8a94f379cafdbcea41d1fb894` |
| `org/openml/www/datasets/6/dataset_6.pq` | 186,475 | `8333f0264359c5d8a83a2ec3a9b230d429c202267b66f40102cd1cf9c9b84b08` |
| `org/openml/www/datasets/6/description.xml` | 3,019 | `54d3119d743cf3f1ed84e88b42581ec0ab251bfbe0323997d0037e1098c85d70` |
| `org/openml/www/datasets/6/features.xml` | 7,576 | `0f0f772784fa296ede19c488c7f55b47bc91a0d67c6b15ada73fec34ee98bd2c` |
| `org/openml/www/datasets/6/features.xml.pkl` | 1,058 | `06baebe5f11823c73b88213f76dbacf4689aed774e2d1d657fd2749d21f9e0de` |
| `org/openml/www/datasets/6/qualities.xml` | 14,968 | `9b93899c950c435dd07027256b4ff31c142daa30ad0e5ae644f83abf282b17a6` |
| `org/openml/www/datasets/6/qualities.xml.pkl` | 3,646 | `71e08fd617644ba01dbdbb18cc486bce42b0be1d3f243107508dc6b98a9e7421` |

## Reproducing

```
python -m pytest -q                                        # tests
python run.py --dataset 181 --selector cs_svf              # one selector, one dataset, all folds (benchmark: every selector, 22 datasets)
python scripts/validate.py results_full/                   # check result files
python analysis/final_v2/final_analysis_v2.py . analysis_final_v2
python analysis/section6/section6_numbers.py .
python analysis/numbers/raw_counts.py .
python analysis/final_v2/effect_sizes.py . analysis_final_v2
python analysis/review_2026_11_18/quick_checks.py . analysis/review_2026_11_18/out
python analysis/review_2026_11_18/pooled_shadow_summary.py .
python figures/make_schematic.py; python figures/make_figures.py
python analysis/numbers/number_gate.py . <manuscript.md> analysis/numbers/out_check
```

Synthetic studies: `scripts/run_synthetic.py`, `scripts/run_nonlinear_synthetic.py` and `scripts/run_d013_ablations.py`
(seeds from `scripts/synthetic_seeds.py`); A9: `scripts/run_pooled_shadow_synthetic.py`, `scripts/run_pooled_shadow_real.py`.
Powershap was run in the separate SHAP 0.45.1 environment. The launchers in `scripts/queues/` show the exact command
lines and thread settings used.

The number check (`analysis/numbers/`) traces every number printed in the manuscript to one file and row of this
archive; `analysis/numbers/out_v15/number_gate.csv` lists each number with its source. The Python version, GPU model
and the Powershap and Shap-select versions are read from `ENVIRONMENT.md`; the package versions are also in the
locked package lists.
GPU runs (the nonlinear design and ablation A7) used an NVIDIA RTX 3070; everything compared with the real-data
benchmark ran on the CPU.

## Tables and figures of the current manuscript

The current manuscript is a shorter version of v15 with the BorutaShap comparison added. Its results come from these files.

| Item | Files |
|---|---|
| Table 3, Figure 2 | `analysis_final_v2/stability_per_dataset.csv`, `analysis/stability_fixedk/outputs/`, `analysis/review_2026_11_18/out/b4_real_stability.csv`, `analysis/borutashap_2026_12_28/out/borutashap_stability_per_dataset.csv` |
| Table 4, Figure 3, Tables S10 and S17a to S17d | `analysis_final_v2/` (`effect_sizes.csv`, `friedman.csv`, `wilcoxon_holm_full_family.csv`, `bayes_signed_rank.csv`, `wins_ties_losses.csv`), `analysis/audit/powershap_shap045_compare.csv`; BorutaShap rows: `borutashap_effects.csv` and `borutashap_tests.csv` in `analysis/borutashap_2026_12_28/out/` |
| Table 5, Figure 4, Table S19a | `analysis_final_v2/ablations_synthetic.csv`, `analysis_final_v2/section6_values.csv`, `analysis/review_2026_11_18/out/b4_synthetic.csv` |
| Tables S17e to S17g | `analysis/borutashap_2026_12_28/out/` |
| Table S17h | output of `analysis/borutashap_2026_12_28/borutashap_synthetic.py` |
| Table S19b | `analysis/retiming/retiming_summary.csv` |
| Figures 1 to 4 and S1 | `figures/current/` (`figure1.py`, `figure4.py`, `make_figures_current.py`) |

## Where each table, figure and supplement of version v15 comes from

Built from the number check. Result files hold the printed values (← the script that writes them); design constants and inputs are code or metadata files read directly.

| Item | Result files ← generating script | Design constants and inputs |
|---|---|---|
| Table 1 | — | `cssvf/selectors/cs_svf.py` |
| Table 2 | `analysis/audit/fold_p_range.csv` ← `analysis/audit/v9_text_sources.py` | `cssvf/datasets.py`, `data_meta/dataset_table.csv` |
| Table 3 | no traced numbers (text, design or references only) | |
| Table 4 | `analysis_final_v2/ablations_synthetic.csv` ← `analysis/final_v2/final_analysis_v2.py`; `analysis_final_v2/results_summary.md` ← `analysis/final_v2/final_analysis_v2.py`; `analysis_final_v2/section6_real_contrast_vs_raw.csv` ← `analysis/section6/section6_numbers.py` | `scripts/run_d013_ablations.py` |
| Table 5 | `analysis_final_v2/friedman.csv` ← `analysis/final_v2/final_analysis_v2.py` | — |
| Table 6 | `analysis/audit/powershap_shap045_compare.csv` ← `analysis/audit/powershap_shap045_compare.py`; `analysis_final_v2/wilcoxon_holm_full_family.csv` ← `analysis/final_v2/final_analysis_v2.py` | — |
| Table 7 | `analysis_final_v2/bayes_signed_rank.csv` ← `analysis/final_v2/final_analysis_v2.py` | `analysis/final_v2/final_analysis_v2.py` |
| Table 8 | `analysis_final_v2/section6_losses.csv` ← `analysis/section6/section6_numbers.py`; `analysis_final_v2/wins_ties_losses.csv` ← `analysis/final_v2/final_analysis_v2.py` | `analysis/final_v2/final_analysis_v2.py`, `data_meta/dataset_table.csv` |
| Table 9 | `analysis/review_2026_11_18/out/b4_real_stability.csv` ← `analysis/review_2026_11_18/pooled_shadow_summary.py`; `analysis/stability_fixedk/outputs/fixedk_stability_per_dataset.csv` ← `analysis/stability_fixedk/fixedk_stability.py`; `analysis_final_v2/stability_per_dataset.csv` ← `analysis/final_v2/final_analysis_v2.py` | `cssvf/splits.py` |
| Table 10 | `analysis/review_2026_11_18/out/b3_table10_reference_rows.csv` ← `analysis/review_2026_11_18/quick_checks.py`; `analysis/review_2026_11_18/out/b4_synthetic.csv` ← `analysis/review_2026_11_18/pooled_shadow_summary.py`; `analysis_final_v2/ablations_synthetic.csv` ← `analysis/final_v2/final_analysis_v2.py` | `cssvf/thresholds.py` |
| Table 11 | `analysis/retiming/retiming_summary.csv` ← `analysis/retiming/retiming_summary.py` | `analysis/audit/lock/cs-svf_pip_freeze.txt`, `analysis/audit/lock/ps045_pip_freeze.txt`, `analysis/retiming/PLAN.md` |
| Table S10 | `analysis_final_v2/effect_sizes.csv` ← `analysis/final_v2/effect_sizes.py` | — |
| Table S11 | `analysis/audit/duplicate_sensitivity_wilcoxon.csv` ← `analysis/audit/duplicate_sensitivity.py` | `analysis/audit/duplicate_sensitivity.py` |
| Figure 1 | `figures/out/figure1_method.{pdf,png}` ← `figures/make_schematic.py`; caption numbers: — | `cssvf/selectors/cs_svf.py` |
| Figure 2 | `figures/out/figure2_equivalence.{pdf,png}` ← `figures/make_figures.py (fig2)`; caption numbers: — | `analysis/final_v2/final_analysis_v2.py`, `data_meta/dataset_table.csv`, `figures/make_figures.py` |
| Figure 3 | `figures/out/figure3_size_and_losses.{pdf,png}` ← `figures/make_figures.py (fig3)`; caption numbers: `analysis_final_v2/results_summary.md` | `analysis/final_v2/final_analysis_v2.py` |
| Figure 4 | `figures/out/figure4_stability.{pdf,png}` ← `figures/make_figures.py (fig1)`; caption numbers: `analysis/stability_fixedk/outputs/fixedk_summary.md` | `cssvf/splits.py` |
| Figure 5 | `figures/out/figure5_contrast_vs_raw.{pdf,png}` ← `figures/make_figures.py (fig4)`; caption numbers: `analysis_final_v2/ablations_synthetic.csv`; `analysis_final_v2/section6_values.csv` | `cssvf/thresholds.py` |
| Supplement S1 | `analysis_final_v2/effect_sizes.csv` ← `analysis/final_v2/effect_sizes.py`; `analysis_final_v2/results_summary.md` ← `analysis/final_v2/final_analysis_v2.py` | `analysis/audit/lock/cs-svf_pip_freeze.txt`, `analysis/audit/lock/ps045_pip_freeze.txt`, `cssvf/selectors/baselines.py`, `cssvf/synthetic.py` |
| Supplement S2 | `analysis/audit/powershap_shap045_compare.csv` ← `analysis/audit/powershap_shap045_compare.py`; `analysis/audit/powershap_shap045_compare.md` ← `analysis/audit/powershap_shap045_compare.py`; `analysis/audit/rule5_foldwise_check.csv` ← `analysis/audit/rule5_foldwise_check.py` | `analysis/audit/lock/cs-svf_pip_freeze.txt`, `analysis/audit/lock/powershap-0.1.0.1-requires.txt`, `analysis/audit/lock/ps045_pip_freeze.txt`, `analysis/retiming/PLAN.md`, `cssvf/selectors/baselines.py`, `cssvf/synthetic.py`, `scripts/run_nonlinear_synthetic.py` |
| Supplement S3 | no traced numbers (text, design or references only) | |
| Supplement S4 | `analysis_final_v2/section6_powershap_losses.csv` ← `analysis/section6/section6_numbers.py` | — |
| Supplement S5 | `analysis_final_v2/section6_numbers.md` ← `analysis/section6/section6_numbers.py`; `analysis_final_v2/section6_val50.csv` ← `analysis/section6/section6_numbers.py`; `analysis_final_v2/shap_select_errors.csv` ← `analysis/numbers/raw_counts.py`; `analysis_final_v2/shap_select_status.csv` ← `analysis/numbers/raw_counts.py`; `analysis_final_v2/wilcoxon_holm_full_family.csv` ← `analysis/final_v2/final_analysis_v2.py` | `cssvf/datasets.py`, `cssvf/splits.py`, `scripts/run_real_extra_baselines.py` |
| Supplement S6 | `analysis_final_v2/section6_losses.csv` ← `analysis/section6/section6_numbers.py`; `analysis_final_v2/wins_ties_losses.csv` ← `analysis/final_v2/final_analysis_v2.py` | `analysis/final_v2/final_analysis_v2.py`, `data_meta/dataset_table.csv` |
| Supplement S7 | `analysis_final_v2/section6_real_contrast_vs_raw.csv` ← `analysis/section6/section6_numbers.py`; `analysis_final_v2/section6_values.csv` ← `analysis/section6/section6_numbers.py` | `cssvf/synthetic.py`, `cssvf/thresholds.py` |
| Supplement S8 | `analysis/audit/signflip_diagnostic.csv` ← `analysis/audit/signflip_diagnostic.py`; `analysis_final_v2/section6_values.csv` ← `analysis/section6/section6_numbers.py` | `analysis/audit/signflip_diagnostic.py` |
| Supplement S9 | `analysis_final_v2/pilot_rules.csv` ← `analysis/numbers/raw_counts.py`; `analysis_final_v2/results_summary.md` ← `analysis/final_v2/final_analysis_v2.py`; `analysis_final_v2/wilcoxon_holm_full_family.csv` ← `analysis/final_v2/final_analysis_v2.py` | — |
| Supplement S10 | see Table S10 (the supplement is that table) | |
| Supplement S11 | `analysis/audit/duplicate_sensitivity_wilcoxon.csv` ← `analysis/audit/duplicate_sensitivity.py`; `analysis_final_v2/wilcoxon_holm_full_family.csv` ← `analysis/final_v2/final_analysis_v2.py` | `analysis/audit/duplicate_sensitivity.py`, `cssvf/datasets.py` |

## Not included

| Path | Reason |
|---|---|
| project notes and tracking files | internal working notes, not needed to reproduce any result |
| earlier number-check outputs (`analysis/numbers/out_v7` to `out_v13`) | runs on draft manuscripts, superseded by `out_v14` |
| `results_full\full_q2.log` | run log over 20 MB (40 MB), progress output only |
| `results_full\full_q2b.log` | run log over 20 MB (22 MB), progress output only |
| `results_full\full_q3.log` | run log over 20 MB (148 MB), progress output only |
| `results_full\full_q4.log` | run log over 20 MB (187 MB), progress output only |
| `results_full\_superseded_leak` | superseded or failed run, not used by any reported number |
| `results_full\_superseded_powershap_shap051` | superseded or failed run, not used by any reported number |
| `results\synthetic\seedfix_baselines.err` | run log over 20 MB (76 MB), progress output only |
| `results\synthetic\seedfix_nonlinear.err` | run log over 20 MB (76 MB), progress output only |
| `results\_superseded_seed_collision_2026-11-06` | superseded or failed run, not used by any reported number |
| `results_retiming\_failed_start_2026-10-28` | superseded or failed run, not used by any reported number |
| `results_powershap_shap045/_openml_cache` | raw OpenML downloads (fetch by id; checksums in this README) |
| `openml_cache/` | Raw OpenML downloads; fetch by id (checksums above). |

## Licence

Code: MIT (see `LICENSE`). The datasets are from OpenML under their own licences.
