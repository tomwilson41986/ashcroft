# racing² - US scorecard and data census, 4 Dec 2026

Ledger: us-scorecard-1204. Descriptive only, zero trials. The registration is commit 860d114 (11:33:06 UTC). It reached GitHub at 11:38:40 UTC in the same push as the code (065c23d), and that push started run 47327060550 at 11:38:43 UTC. The ledger lines are stamped 11:35 and 11:55, which match neither the commits nor the push: the amendment line of 4 Dec gives the true times.
Source of every figure below: workflow us-score.yml run 47327060550 (commit 065c23d, artifact us-score 15836574229), stored as reports/us_scorecard/us_scorecard_run47327060550.json and us_census_run47327060550.json. The HRN header figures are from a local run of us/hrn_header.py on winchell_ea_ratings contests/data/morning_lines.sqlite.

**The test years 2018-2026 have been read before (us-bsp-model-1202, us-lay-bsp-1204). No table here generates a hypothesis without a new hold-out.**

## Result

- The stored file is the one the ledger read. We reproduce the pooled MAE of log chance at 0.7235 (0.723549), the last-run baseline at 0.8564, uniform at 0.9510, the winners' log loss at 1.6019 for the BSP and 1.8629 for M0, and the 168,028-race blend sample. 1,467,612 runners in 194,048 races, 1 Jan 2018 to 30 Nov 2026, every row joined to the targets, no duplicates.
- On the primary measure, MAE weighted by the BSP chance, M0 scores 0.5671. The mean of the last 3 chances scores 0.6784, a uniform field 0.7168 and the last-run chance 0.7601.
- M0 is compressed. Its bias runs from -0.79 at odds-on to +1.57 at 55 and over: favourites too long, outsiders too short. Between 5.0 and 13.0 a uniform field is closer to the BSP than M0 (0.27 and 0.30 against 0.41 and 0.45, unweighted), as it must be near the average price of a field.
- Error rises with field size, from 0.5128 weighted at 6 or fewer runners to 0.6489 at 11 or more. By year it is flat: 0.5485 to 0.5837.
- The BSP's own winners' log loss sits between 1.5750 (2026) and 1.6730 (2020). M0 is 0.25 to 0.28 behind it in every year.
- The targets hold harness racing. 8 tracks named "(Harness)" carry 52,023 scored runners in 6,644 races, at 0.62 to 0.79 weighted against 0.5671 pooled. Five of M0's six worst tracks are harness. us/data.py drops harness on the race name only; these carry it in the track name. Two quarter-horse tracks, "(Qh)", carry 5,653 more. We have not changed the targets here: that would change the fit.
- Tracks are also split in two by spelling ("Charles Town" and "Charlt", "Woodbine" and "Woodb"), so a horse's track record resets when Betfair changes the name.
- The Betfair Historic BASIC bundle holds 71,212 US WIN markets from Jan 2024 to early Oct 2026, 67,901 of them in our BSP targets. It carries the last traded price only: no volume, no book. 11.2% of runner rows had traded by 60 minutes out, 56.3% by 15 minutes and 80.1% by 1 minute.
- us/hrn_header.py reads distance, surface, class and purse from 281 of 281 race headers on the local HRN pages.

## Scorecard

Columns: "M0 weighted" is the primary measure, mean |log p_m0 - log p_bsp| weighted by the BSP chance. "M0", "last run", "mean of 3" and "uniform" are the same error unweighted. "bias" is the mean of log p_m0 - log p_bsp: above zero, M0 is too short. KL is KL(p_bsp || p) a race. A band cuts races apart, so it has no KL.

### Pooled

| price | MAE weighted by BSP chance (primary) | MAE unweighted | KL a race | winners' log loss |
|---|---:|---:|---:|---:|
| M0 | 0.5671 | 0.7235 | 0.2505 | 1.8629 |
| last-run chance | 0.7601 | 0.8564 | 0.4067 | 2.0216 |
| mean of last 3 chances | 0.6784 | 0.8030 | 0.3390 | 1.9539 |
| uniform field | 0.7168 | 0.9510 | 0.3832 | 1.9933 |
| BSP itself | - | - | - | 1.6019 |

M0 weighted by money matched before the off: 0.6030. M0 bias (mean log p_m0 - log p_bsp): +0.3060 unweighted, -0.2505 weighted by BSP chance.

### By BSP band (MAE of log chance; M0 weighted is the primary)

|  | runners | races | M0 weighted | M0 | last run | mean of 3 | uniform | bias |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [1.0, 2.0) | 31,573 | 31,545 | 0.7909 | 0.7891 | 0.9134 | 0.9065 | 1.3268 | -0.7883 |
| [2.0, 3.0) | 89,807 | 82,906 | 0.6555 | 0.6497 | 0.8170 | 0.7750 | 1.0111 | -0.6372 |
| [3.0, 5.0) | 214,041 | 137,704 | 0.5024 | 0.4961 | 0.7135 | 0.6180 | 0.6241 | -0.4137 |
| [5.0, 8.0) | 236,126 | 141,620 | 0.4139 | 0.4123 | 0.6590 | 0.5252 | 0.2683 | -0.1469 |
| [8.0, 13.0) | 233,439 | 140,504 | 0.4425 | 0.4466 | 0.6789 | 0.5500 | 0.3038 | 0.1440 |
| [13.0, 21.0) | 202,616 | 129,262 | 0.5949 | 0.6033 | 0.7810 | 0.6855 | 0.7175 | 0.4500 |
| [21.0, 34.0) | 156,960 | 109,575 | 0.8131 | 0.8232 | 0.9169 | 0.8776 | 1.1735 | 0.7422 |
| [34.0, 55.0) | 115,436 | 87,080 | 1.0523 | 1.0631 | 1.0691 | 1.0956 | 1.6311 | 1.0221 |
| [55.0, 1001.0) | 187,538 | 109,961 | 1.4432 | 1.5808 | 1.3976 | 1.5582 | 2.5439 | 1.5728 |

The nine rows hold 1,467,536 runners. Runners in no band row: 76 of 1,467,612 scored (their BSP is not held in this run's file). Found by summing the stored JSON after the run; us/score.py now counts them and gives their BSP range on its next registered run.

### By field size (runners with a BSP)

|  | runners | races | M0 weighted | M0 | last run | mean of 3 | uniform | bias | KL M0 | KL last run |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| <=6 | 333,191 | 60,154 | 0.5128 | 0.6528 | 0.8101 | 0.7408 | 0.8569 | 0.2558 | 0.2108 | 0.3703 |
| 7-8 | 584,579 | 78,421 | 0.5708 | 0.7148 | 0.8538 | 0.7962 | 0.9423 | 0.2959 | 0.2525 | 0.4109 |
| 9-10 | 403,052 | 42,758 | 0.6122 | 0.7618 | 0.8783 | 0.8373 | 1.0046 | 0.3348 | 0.2836 | 0.4347 |
| 11+ | 146,790 | 12,715 | 0.6489 | 0.8141 | 0.9116 | 0.8768 | 1.0521 | 0.3809 | 0.3139 | 0.4592 |

### By year

|  | runners | races | M0 weighted | M0 | last run | mean of 3 | uniform | bias | KL M0 | KL last run |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018 | 196,354 | 25,671 | 0.5837 | 0.7389 | 0.8608 | 0.8082 | 0.9653 | 0.3226 | 0.2640 | 0.4140 |
| 2019 | 156,907 | 20,653 | 0.5818 | 0.7417 | 0.8655 | 0.8148 | 0.9841 | 0.3230 | 0.2633 | 0.4134 |
| 2020 | 108,336 | 13,430 | 0.5649 | 0.7069 | 0.8206 | 0.7828 | 0.9585 | 0.2941 | 0.2464 | 0.3840 |
| 2021 | 133,819 | 17,786 | 0.5597 | 0.7111 | 0.8310 | 0.7851 | 0.9282 | 0.3000 | 0.2438 | 0.3836 |
| 2022 | 159,967 | 21,795 | 0.5485 | 0.6916 | 0.8269 | 0.7725 | 0.9021 | 0.2806 | 0.2351 | 0.3828 |
| 2023 | 168,614 | 22,472 | 0.5578 | 0.7122 | 0.8530 | 0.7967 | 0.9293 | 0.2962 | 0.2428 | 0.4044 |
| 2024 | 194,305 | 25,608 | 0.5699 | 0.7312 | 0.8690 | 0.8151 | 0.9598 | 0.3132 | 0.2526 | 0.4193 |
| 2025 | 189,166 | 24,890 | 0.5630 | 0.7375 | 0.8832 | 0.8242 | 0.9721 | 0.3136 | 0.2490 | 0.4184 |
| 2026 | 160,144 | 21,743 | 0.5704 | 0.7268 | 0.8736 | 0.8108 | 0.9509 | 0.2999 | 0.2527 | 0.4231 |

### By track (2,000+ scored runners, largest first)

|  | runners | races | M0 weighted | M0 | last run | mean of 3 | uniform | bias | KL M0 | KL last run |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Gulfstream Park | 76,193 | 9,947 | 0.5530 | 0.7059 | 0.8300 | 0.7857 | 0.9199 | 0.2906 | 0.2389 | 0.3780 |
| Philadelphia | 60,640 | 8,177 | 0.5400 | 0.6676 | 0.7969 | 0.7368 | 0.9169 | 0.2587 | 0.2247 | 0.3687 |
| Charles Town | 55,260 | 7,496 | 0.5669 | 0.7285 | 0.8800 | 0.8145 | 1.0512 | 0.3102 | 0.2493 | 0.4244 |
| Woodbine | 53,901 | 6,675 | 0.5160 | 0.6393 | 0.7709 | 0.7136 | 0.8291 | 0.2370 | 0.2093 | 0.3411 |
| Laurel Park | 45,312 | 5,986 | 0.5405 | 0.6876 | 0.8344 | 0.7667 | 0.8772 | 0.2696 | 0.2292 | 0.3806 |
| Parx | 34,892 | 4,377 | 0.5105 | 0.6162 | 0.7416 | 0.6841 | 0.8796 | 0.2204 | 0.2040 | 0.3303 |
| Tampa Bay Downs | 34,768 | 4,286 | 0.5700 | 0.7408 | 0.8654 | 0.8277 | 0.9955 | 0.3184 | 0.2539 | 0.4121 |
| Penn National | 33,322 | 5,144 | 0.5110 | 0.6503 | 0.8039 | 0.7343 | 0.8904 | 0.2545 | 0.2067 | 0.3661 |
| Santa Anita Park | 31,144 | 4,223 | 0.5825 | 0.7651 | 0.9065 | 0.8459 | 0.9656 | 0.3462 | 0.2664 | 0.4329 |
| Charlt | 29,632 | 4,007 | 0.5758 | 0.7359 | 0.8649 | 0.8157 | 1.0719 | 0.3256 | 0.2563 | 0.4126 |
| Finger Lakes | 29,158 | 4,301 | 0.5401 | 0.6895 | 0.8406 | 0.7976 | 0.9671 | 0.2816 | 0.2278 | 0.4013 |
| Delta Downs | 28,809 | 3,527 | 0.5837 | 0.7395 | 0.8613 | 0.8199 | 1.0035 | 0.3199 | 0.2607 | 0.4163 |
| Woodb | 28,195 | 3,359 | 0.5352 | 0.6668 | 0.7975 | 0.7365 | 0.8792 | 0.2586 | 0.2249 | 0.3615 |
| Evangeline Downs | 28,059 | 3,667 | 0.5574 | 0.7154 | 0.8481 | 0.7956 | 0.9700 | 0.3006 | 0.2433 | 0.4020 |
| Aqueduct | 28,022 | 3,857 | 0.5209 | 0.6724 | 0.8166 | 0.7559 | 0.9022 | 0.2635 | 0.2158 | 0.3622 |
| Mountaineer Park | 26,893 | 3,967 | 0.5716 | 0.7275 | 0.8648 | 0.8179 | 0.9752 | 0.3048 | 0.2529 | 0.4194 |
| Penn | 26,823 | 3,815 | 0.5170 | 0.6348 | 0.7563 | 0.7039 | 0.8928 | 0.2483 | 0.2083 | 0.3354 |
| Tampa | 25,965 | 3,197 | 0.5901 | 0.7491 | 0.8604 | 0.8291 | 0.9836 | 0.3205 | 0.2674 | 0.4088 |
| Turf Paradise | 24,944 | 3,345 | 0.5862 | 0.7521 | 0.8679 | 0.8336 | 0.9867 | 0.3157 | 0.2660 | 0.4193 |
| Delaware Park | 23,965 | 3,461 | 0.5477 | 0.6918 | 0.8426 | 0.7724 | 0.8944 | 0.2741 | 0.2333 | 0.3921 |
| Mountp | 23,199 | 3,159 | 0.5893 | 0.7584 | 0.8694 | 0.8394 | 1.0621 | 0.3406 | 0.2688 | 0.4206 |
| Deltad | 23,063 | 2,685 | 0.5959 | 0.7337 | 0.8415 | 0.8093 | 1.0276 | 0.3232 | 0.2679 | 0.4067 |
| Tpara | 22,547 | 2,938 | 0.5778 | 0.7308 | 0.8182 | 0.7898 | 1.0016 | 0.3193 | 0.2573 | 0.3743 |
| Churchill Downs | 22,466 | 2,713 | 0.5905 | 0.7677 | 0.9178 | 0.8463 | 0.9410 | 0.3429 | 0.2720 | 0.4419 |
| Remington Park | 22,141 | 2,827 | 0.5965 | 0.7808 | 0.9257 | 0.8720 | 0.9843 | 0.3556 | 0.2730 | 0.4574 |
| Horseshoe Indianapolis | 21,570 | 2,755 | 0.5971 | 0.7715 | 0.9393 | 0.8640 | 0.9862 | 0.3342 | 0.2756 | 0.4798 |
| Saratoga | 21,507 | 2,742 | 0.5587 | 0.7246 | 0.8561 | 0.7925 | 0.9075 | 0.3243 | 0.2447 | 0.3948 |
| Golden Gate Fields | 20,134 | 3,014 | 0.5137 | 0.6423 | 0.7704 | 0.7277 | 0.8275 | 0.2391 | 0.2097 | 0.3380 |
| Aque | 19,380 | 2,614 | 0.5375 | 0.6912 | 0.8122 | 0.7670 | 0.9413 | 0.2777 | 0.2277 | 0.3664 |
| Hawthorne | 17,470 | 2,487 | 0.5793 | 0.7493 | 0.8884 | 0.8303 | 0.9853 | 0.3233 | 0.2607 | 0.4370 |
| Oaklawn Park | 16,965 | 1,854 | 0.6100 | 0.7956 | 0.9167 | 0.8795 | 1.0155 | 0.3583 | 0.2871 | 0.4533 |
| Monmouth Park | 16,824 | 2,331 | 0.5767 | 0.7288 | 0.8749 | 0.8154 | 0.9280 | 0.3068 | 0.2534 | 0.4259 |
| Turfway Park | 16,453 | 1,728 | 0.5746 | 0.7122 | 0.8632 | 0.8193 | 0.8958 | 0.2647 | 0.2546 | 0.4170 |
| Keeneland | 16,269 | 1,827 | 0.6668 | 0.8756 | 0.9885 | 0.9332 | 1.0063 | 0.4447 | 0.3367 | 0.4999 |
| Belmont | 16,069 | 2,134 | 0.5236 | 0.6672 | 0.8052 | 0.7436 | 0.8872 | 0.2672 | 0.2175 | 0.3590 |
| Fingl | 15,510 | 2,235 | 0.5284 | 0.6730 | 0.8071 | 0.7746 | 1.0011 | 0.2913 | 0.2183 | 0.3791 |
| Belmont Park | 15,030 | 1,927 | 0.5395 | 0.6880 | 0.8304 | 0.7677 | 0.9015 | 0.2828 | 0.2288 | 0.3809 |
| Meadow (Harness) | 14,812 | 1,749 | 0.7296 | 0.9395 | 1.0766 | 1.0070 | 1.0965 | 0.4684 | 0.3905 | 0.5985 |
| Evangd | 14,455 | 1,890 | 0.5612 | 0.7196 | 0.8230 | 0.7863 | 1.0067 | 0.3161 | 0.2441 | 0.3717 |
| Belmont At The Big A | 14,372 | 1,879 | 0.5488 | 0.7274 | 0.8772 | 0.8020 | 0.9532 | 0.3174 | 0.2382 | 0.4041 |
| Del Mar | 14,200 | 1,674 | 0.6107 | 0.7902 | 0.9114 | 0.8560 | 0.9910 | 0.3623 | 0.2861 | 0.4426 |
| Canterbury Park | 14,159 | 2,022 | 0.5803 | 0.7343 | 0.8763 | 0.8239 | 0.9266 | 0.3021 | 0.2615 | 0.4321 |
| Fair Grounds | 14,091 | 1,726 | 0.6330 | 0.8178 | 0.9367 | 0.9031 | 1.0214 | 0.3817 | 0.3049 | 0.4721 |
| Remp | 14,062 | 1,585 | 0.6274 | 0.8138 | 0.9258 | 0.8895 | 0.9934 | 0.3805 | 0.2997 | 0.4544 |
| Mountaineer | 13,321 | 1,889 | 0.5732 | 0.7385 | 0.8680 | 0.8224 | 1.0123 | 0.3145 | 0.2560 | 0.4218 |
| Delaw | 13,075 | 1,905 | 0.5604 | 0.6925 | 0.8132 | 0.7639 | 0.9100 | 0.2840 | 0.2421 | 0.3794 |
| Monm | 12,179 | 1,665 | 0.5812 | 0.7422 | 0.8640 | 0.8015 | 1.0223 | 0.3299 | 0.2589 | 0.3982 |
| Presque Isle Downs | 12,013 | 1,827 | 0.5333 | 0.6822 | 0.8151 | 0.7670 | 0.8912 | 0.2755 | 0.2262 | 0.3769 |
| Prairie Meadows | 11,026 | 1,743 | 0.5765 | 0.7302 | 0.8761 | 0.8268 | 0.8827 | 0.3075 | 0.2591 | 0.4287 |
| Fort Erie | 10,628 | 1,664 | 0.5086 | 0.6258 | 0.7982 | 0.7275 | 0.8277 | 0.2239 | 0.2031 | 0.3697 |
| Hawth | 10,003 | 1,276 | 0.5522 | 0.6986 | 0.8073 | 0.7718 | 0.9390 | 0.2922 | 0.2390 | 0.3672 |
| Louisiana Downs | 9,939 | 1,357 | 0.5810 | 0.7420 | 0.8970 | 0.8263 | 0.9821 | 0.3116 | 0.2598 | 0.4404 |
| Doverd (Harness) | 9,876 | 1,229 | 0.6760 | 0.8304 | 0.9428 | 0.8759 | 1.0538 | 0.3854 | 0.3400 | 0.5033 |
| Sunp | 9,851 | 1,164 | 0.5596 | 0.6713 | 0.7879 | 0.7420 | 0.9295 | 0.2663 | 0.2384 | 0.3757 |
| Will Rogers Downs | 9,425 | 1,391 | 0.5623 | 0.7423 | 0.9010 | 0.8397 | 1.0120 | 0.3279 | 0.2481 | 0.4454 |
| Sara | 9,348 | 1,216 | 0.5455 | 0.6899 | 0.8128 | 0.7553 | 0.8521 | 0.2856 | 0.2334 | 0.3643 |
| Sam Houston | 9,145 | 1,161 | 0.5973 | 0.7607 | 0.9198 | 0.8435 | 0.9572 | 0.3261 | 0.2724 | 0.4629 |
| Emerald | 8,959 | 1,279 | 0.5376 | 0.6648 | 0.7727 | 0.7329 | 0.8386 | 0.2475 | 0.2255 | 0.3330 |
| Harrahs (Harness) | 8,560 | 1,152 | 0.7919 | 1.0280 | 1.1588 | 1.0704 | 1.1408 | 0.5192 | 0.4493 | 0.6671 |
| Belterra Park | 8,353 | 1,389 | 0.6165 | 0.7596 | 0.9602 | 0.8909 | 0.8918 | 0.2843 | 0.2868 | 0.5149 |
| Colonial Downs | 8,168 | 1,035 | 0.5843 | 0.7720 | 0.9204 | 0.8638 | 0.9995 | 0.3528 | 0.2679 | 0.4538 |
| Keenl | 7,727 | 862 | 0.6728 | 0.8603 | 0.9713 | 0.9204 | 0.9385 | 0.4145 | 0.3364 | 0.4943 |
| Samh | 7,343 | 922 | 0.6242 | 0.8042 | 0.9411 | 0.8791 | 1.0454 | 0.3814 | 0.2966 | 0.4844 |
| Lone | 7,228 | 869 | 0.6252 | 0.8087 | 0.9108 | 0.8694 | 1.0683 | 0.3884 | 0.2947 | 0.4408 |
| Willrd | 6,478 | 839 | 0.5641 | 0.7349 | 0.8546 | 0.8233 | 1.0042 | 0.3162 | 0.2477 | 0.4084 |
| Turfway | 6,299 | 760 | 0.5701 | 0.7217 | 0.8241 | 0.8074 | 0.9616 | 0.3137 | 0.2511 | 0.3805 |
| Zia Park | 6,055 | 776 | 0.6770 | 0.8990 | 1.0289 | 0.9836 | 1.1023 | 0.4587 | 0.3460 | 0.5509 |
| Forte | 5,901 | 930 | 0.5193 | 0.6491 | 0.8464 | 0.7667 | 0.8656 | 0.2214 | 0.2144 | 0.4012 |
| Prisled | 5,818 | 794 | 0.5248 | 0.6705 | 0.7927 | 0.7466 | 0.8994 | 0.2704 | 0.2187 | 0.3483 |
| Lone Star Park | 5,681 | 759 | 0.5749 | 0.7410 | 0.8829 | 0.8114 | 0.9380 | 0.3214 | 0.2563 | 0.4315 |
| Emerald Downs | 5,626 | 845 | 0.5874 | 0.7274 | 0.8783 | 0.8200 | 0.8566 | 0.2841 | 0.2645 | 0.4379 |
| Freehold (Harness) | 5,112 | 704 | 0.7241 | 0.8823 | 1.0391 | 0.9436 | 1.0140 | 0.3857 | 0.3756 | 0.5994 |
| Sunland Park | 4,903 | 635 | 0.6089 | 0.7975 | 0.9150 | 0.8772 | 1.0575 | 0.3727 | 0.2846 | 0.4444 |
| Plain (Harness) | 4,643 | 629 | 0.7161 | 0.9142 | 1.0771 | 0.9915 | 1.0168 | 0.4236 | 0.3821 | 0.6164 |
| Pimlico | 4,511 | 607 | 0.5441 | 0.7042 | 0.8611 | 0.7819 | 0.8586 | 0.3039 | 0.2331 | 0.4029 |
| Louis | 4,445 | 595 | 0.5526 | 0.6809 | 0.8165 | 0.7712 | 0.9220 | 0.2666 | 0.2342 | 0.3807 |
| Hastings | 4,252 | 618 | 0.5405 | 0.6784 | 0.7745 | 0.7542 | 0.8564 | 0.2715 | 0.2312 | 0.3362 |
| Woodb (Harness) | 4,117 | 517 | 0.6180 | 0.7531 | 0.8727 | 0.8166 | 0.9363 | 0.3190 | 0.2861 | 0.4389 |
| Ziap | 3,620 | 426 | 0.6634 | 0.8474 | 0.9347 | 0.9016 | 1.0857 | 0.4196 | 0.3286 | 0.4675 |
| Los Alamitos | 3,595 | 536 | 0.5674 | 0.7591 | 0.9867 | 0.8770 | 0.9549 | 0.3280 | 0.2567 | 0.5154 |
| Remp (Qh) | 3,435 | 378 | 0.5721 | 0.6904 | 0.8168 | 0.7760 | 0.8004 | 0.3037 | 0.2481 | 0.3891 |
| Ellis Park | 2,973 | 359 | 0.5688 | 0.7362 | 0.8893 | 0.8134 | 0.8850 | 0.3221 | 0.2525 | 0.4131 |
| Hawth (Harness) | 2,711 | 361 | 0.6557 | 0.9154 | 1.0551 | 1.0020 | 1.1016 | 0.4445 | 0.3387 | 0.5307 |
| Kentucky Downs | 2,654 | 249 | 0.6527 | 0.8824 | 1.0036 | 0.9334 | 1.0439 | 0.4621 | 0.3260 | 0.5090 |
| Louis (Qh) | 2,218 | 315 | 0.4612 | 0.5457 | 0.6421 | 0.6082 | 0.6715 | 0.1973 | 0.1627 | 0.2520 |
| Fraserd (Harness) | 2,192 | 303 | 0.6562 | 0.8092 | 0.9296 | 0.8417 | 1.0030 | 0.3479 | 0.3224 | 0.4765 |

### Reliability: 10 equal-count bins of M0's chance

| bin | runners | M0 from | M0 to | mean M0 | mean BSP chance | share won | winners |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 146,719 | 0.0038 | 0.0389 | 0.0255 | 0.0305 | 0.0294 | 4,316 |
| 2 | 146,719 | 0.0389 | 0.0600 | 0.0499 | 0.0577 | 0.0585 | 8,579 |
| 3 | 146,719 | 0.0600 | 0.0777 | 0.0690 | 0.0768 | 0.0766 | 11,241 |
| 4 | 146,719 | 0.0777 | 0.0951 | 0.0864 | 0.0928 | 0.0939 | 13,772 |
| 5 | 146,719 | 0.0951 | 0.1136 | 0.1042 | 0.1092 | 0.1109 | 16,275 |
| 6 | 146,718 | 0.1136 | 0.1350 | 0.1240 | 0.1267 | 0.1274 | 18,699 |
| 7 | 146,719 | 0.1350 | 0.1610 | 0.1474 | 0.1468 | 0.1472 | 21,595 |
| 8 | 146,719 | 0.1610 | 0.1956 | 0.1772 | 0.1727 | 0.1734 | 25,436 |
| 9 | 146,719 | 0.1956 | 0.2508 | 0.2204 | 0.2099 | 0.2100 | 30,806 |
| 10 | 146,719 | 0.2508 | 1.0000 | 0.3181 | 0.2989 | 0.2940 | 43,131 |

### Winners' log loss by year (races with one winner)

| year | races | BSP | M0 | last run | mean of 3 | uniform |
|---|---:|---:|---:|---:|---:|---:|
| 2018 | 25,506 | 1.6020 | 1.8672 | 2.0163 | 1.9520 | 2.0101 |
| 2019 | 20,579 | 1.5828 | 1.8607 | 2.0110 | 1.9511 | 2.0010 |
| 2020 | 13,404 | 1.6730 | 1.9215 | 2.0637 | 2.0034 | 2.0601 |
| 2021 | 17,745 | 1.6078 | 1.8629 | 2.0017 | 1.9457 | 1.9877 |
| 2022 | 21,753 | 1.6017 | 1.8486 | 1.9971 | 1.9327 | 1.9639 |
| 2023 | 22,435 | 1.6111 | 1.8634 | 2.0275 | 1.9572 | 1.9852 |
| 2024 | 25,552 | 1.6041 | 1.8679 | 2.0416 | 1.9666 | 1.9954 |
| 2025 | 24,856 | 1.5878 | 1.8556 | 2.0267 | 1.9552 | 1.9957 |
| 2026 | 21,704 | 1.5750 | 1.8400 | 2.0168 | 1.9365 | 1.9626 |

### Against the ledger (us-bsp-model-1202)

| figure | this run | ledger |
|---|---:|---:|
| mae_last_run | 0.8564 | 0.8564 |
| mae_uniform | 0.9510 | 0.9510 |
| logloss_bsp | 1.6019 | 1.6019 |
| logloss_m0 | 1.8629 | 1.8629 |
| blend_races_2019_26 | 168,028 | 168,028 |

## Census: US WIN markets in the Betfair Historic BASIC bundle

The bundle is one object of 4,404,215,808 bytes (sources/betfair_historic/bundles/horse_racing_basic_2024.tar), cut short after 904,002 files at BASIC/2026/Oct/4. We did not download it. The count is from the WIN tables au/historic.py parsed from it on 4 Nov 2026 (sources/betfair_historic/horse_racing_win_<year>.parquet), country code US.

- 71,212 US WIN markets, 620,590 runner rows, 513,328 with a BSP (82.7%) and 511,579 with a result.
- 33 whole months, Jan 2024 to Sep 2026, at 1,676 to 2,714 markets a month. Dec 2023 (15 markets) and Oct 2026 (141) are the cut ends.
- 67,901 of the 71,212 markets (95.4%) are in sources/us/bsp_targets.parquet.
- Runner rows with a last traded price: first trade 520,115 (83.8%), 24 hours out 540 (0.1%), 60 minutes 69,731 (11.2%), 15 minutes 349,350 (56.3%), 1 minute 497,199 (80.1%), close 519,452 (83.7%).
- Fields: the tables hold market_id, event_id, country, venue, market_time, market_name, selection_id, runner_name, runner_status, won, bsp and the six last-traded-price marks. In the first 8 MB of the tar (1,801 stream files, 105,340 messages, 1 Jan to 3 Jan 2024, 1,695 of the 27,932 market definitions American) every runner change carries "ltp" and "id" and nothing else: no traded volume, no book, no SP near or far.
- The market name does not say harness, so we cannot split harness from thoroughbred in the bundle from here. The 95.4% match to the targets, which hold harness tracks, says the bundle holds them too.
- All WIN markets in the tables by country: AU 88,519, US 71,212, GB 28,536, NZ 14,316, FR 13,962, ZA 8,319, IE 8,225.
- The HRN database in S3 (sources/us/hrn/morning_lines.sqlite) is 203,599,872 bytes. Its pages by slug and month: no data found here, it was not opened.

| month | markets | venues | runners | with BSP | with result | first trade | T-24h | T-60 | T-15 | T-1 | close | markets in BSP targets |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2023-12 | 15 | 2 | 108 | 102 | 102 | 104 | 0 | 10 | 87 | 104 | 104 | 15 |
| 2024-01 | 1,768 | 16 | 16,086 | 12,578 | 12,570 | 12,769 | 1 | 1,054 | 8,932 | 12,112 | 12,763 | 1,586 |
| 2024-02 | 1,865 | 16 | 16,306 | 14,145 | 14,140 | 14,280 | 0 | 877 | 9,985 | 13,859 | 14,272 | 1,810 |
| 2024-03 | 1,999 | 17 | 17,244 | 14,979 | 14,976 | 15,150 | 7 | 1,046 | 10,494 | 14,681 | 15,139 | 1,970 |
| 2024-04 | 1,676 | 24 | 14,729 | 12,521 | 12,486 | 12,687 | 8 | 1,715 | 7,912 | 12,228 | 12,678 | 1,622 |
| 2024-05 | 2,370 | 27 | 19,790 | 16,723 | 16,706 | 16,888 | 10 | 1,720 | 10,224 | 16,231 | 16,884 | 2,344 |
| 2024-06 | 2,535 | 27 | 21,383 | 17,989 | 17,974 | 18,214 | 8 | 1,594 | 10,009 | 17,311 | 18,197 | 2,455 |
| 2024-07 | 2,519 | 27 | 21,329 | 17,302 | 17,284 | 17,687 | 2 | 1,823 | 10,190 | 16,938 | 17,667 | 2,384 |
| 2024-08 | 2,714 | 26 | 23,537 | 19,063 | 19,043 | 19,603 | 3 | 2,455 | 10,748 | 18,358 | 19,585 | 2,591 |
| 2024-09 | 2,531 | 29 | 22,170 | 18,573 | 18,554 | 18,915 | 15 | 2,357 | 11,947 | 18,158 | 18,903 | 2,465 |
| 2024-10 | 2,265 | 22 | 20,859 | 17,636 | 17,628 | 17,951 | 2 | 1,713 | 10,711 | 17,248 | 17,944 | 2,229 |
| 2024-11 | 2,265 | 20 | 20,229 | 17,239 | 17,234 | 17,519 | 179 | 2,595 | 10,700 | 16,514 | 17,493 | 2,192 |
| 2024-12 | 1,880 | 21 | 17,314 | 14,212 | 14,182 | 14,510 | 5 | 2,354 | 9,502 | 13,856 | 14,499 | 1,756 |
| 2025-01 | 1,942 | 15 | 18,252 | 14,557 | 14,547 | 14,787 | 7 | 2,301 | 10,667 | 13,849 | 14,766 | 1,777 |
| 2025-02 | 1,835 | 15 | 16,579 | 13,663 | 13,636 | 13,851 | 2 | 2,585 | 10,265 | 13,174 | 13,832 | 1,699 |
| 2025-03 | 1,988 | 18 | 17,595 | 15,091 | 15,052 | 15,320 | 7 | 2,451 | 11,144 | 14,677 | 15,311 | 1,930 |
| 2025-04 | 1,858 | 24 | 16,691 | 13,933 | 13,902 | 14,105 | 4 | 2,174 | 9,856 | 13,613 | 14,083 | 1,779 |
| 2025-05 | 2,532 | 33 | 21,031 | 17,183 | 17,152 | 17,455 | 26 | 2,399 | 11,717 | 16,754 | 17,437 | 2,422 |
| 2025-06 | 2,434 | 27 | 20,614 | 16,693 | 16,626 | 17,037 | 9 | 2,447 | 11,191 | 15,994 | 17,011 | 2,308 |
| 2025-07 | 2,433 | 26 | 20,711 | 16,736 | 16,669 | 16,959 | 14 | 2,709 | 12,283 | 16,271 | 16,933 | 2,309 |
| 2025-08 | 2,681 | 27 | 23,303 | 19,219 | 19,186 | 19,509 | 11 | 3,446 | 14,571 | 18,807 | 19,497 | 2,602 |
| 2025-09 | 2,454 | 29 | 20,928 | 17,520 | 17,486 | 17,748 | 1 | 3,389 | 12,938 | 17,303 | 17,742 | 2,383 |
| 2025-10 | 2,226 | 23 | 20,173 | 16,810 | 16,805 | 17,015 | 46 | 2,882 | 11,858 | 16,340 | 16,996 | 2,099 |
| 2025-11 | 2,074 | 20 | 18,925 | 15,839 | 15,704 | 15,974 | 95 | 2,289 | 10,151 | 15,082 | 15,946 | 1,983 |
| 2025-12 | 1,719 | 19 | 15,892 | 13,071 | 12,838 | 13,046 | 2 | 1,642 | 8,880 | 12,158 | 13,028 | 1,588 |
| 2026-01 | 1,720 | 15 | 15,598 | 12,478 | 12,192 | 12,350 | 7 | 2,001 | 9,090 | 11,807 | 12,333 | 1,512 |
| 2026-02 | 1,772 | 15 | 15,789 | 13,057 | 13,038 | 13,172 | 1 | 1,651 | 9,881 | 12,505 | 13,152 | 1,655 |
| 2026-03 | 1,820 | 15 | 14,980 | 12,950 | 12,919 | 13,073 | 1 | 2,049 | 10,432 | 12,896 | 13,067 | 1,790 |
| 2026-04 | 1,825 | 23 | 15,485 | 13,281 | 13,258 | 13,405 | 8 | 2,140 | 10,027 | 13,188 | 13,395 | 1,793 |
| 2026-05 | 2,207 | 30 | 18,176 | 14,609 | 14,504 | 14,798 | 30 | 2,015 | 10,224 | 14,401 | 14,763 | 2,067 |
| 2026-06 | 2,250 | 28 | 18,628 | 15,537 | 15,420 | 15,599 | 8 | 1,782 | 10,481 | 15,045 | 15,589 | 2,175 |
| 2026-07 | 2,481 | 26 | 20,861 | 15,717 | 15,489 | 15,840 | 2 | 1,523 | 10,377 | 14,915 | 15,768 | 2,199 |
| 2026-08 | 2,223 | 26 | 19,207 | 15,706 | 15,690 | 15,910 | 11 | 2,125 | 11,639 | 15,264 | 15,899 | 2,157 |
| 2026-09 | 2,195 | 30 | 18,822 | 15,530 | 15,501 | 15,786 | 8 | 2,208 | 9,606 | 14,555 | 15,677 | 2,115 |
| 2026-10 | 141 | 12 | 1,266 | 1,086 | 1,086 | 1,099 | 0 | 210 | 631 | 1,003 | 1,099 | 140 |
| all | 71,212 | - | 620,590 | 513,328 | 511,579 | 520,115 | 540 | 69,731 | 349,350 | 497,199 | 519,452 | 67,901 |

## HRN race headers

us/hrn_header.py on the local snapshot (41 pages, 18-19 Nov 2026, 17 slugs): `python -m us.hrn_header --db .../contests/data/morning_lines.sqlite`.

| | count |
|---|---:|
| pages held | 41 |
| pages with a card | 34 |
| pages with no card (the day index, 7 evening pages) | 7 |
| race headers on the pages | 281 |
| distance read | 281 |
| surface read | 281 |
| class read | 281 |
| purse read | 281 |
| all four read | 281 |
| post time read | 281 |
| claiming price read | 215 |
| class not recognised, kept as text (Hong Kong ratings bands) | 9 |
| races counted once a slug and day | 206 |

Surfaces: dirt 236, turf 34, synthetic 11. Classes: claiming 122, allowance 43, starter 37, maiden claiming 35, maiden 30, other 9, handicap 3, stakes 2. A morning and an evening page of the same card are both counted in the 281.

## Not verified

- us/model.py now lists race_family, field, h_n, h_days and pp_vol for the stored prices. No model run has written them yet; the scorecard joined them from the targets.
- The harness and quarter-horse share of the smaller tracks (under 2,000 scored runners, 21,561 runners at 83 tracks).
- The header parser on the S3 archive: only the 41 local pages were read, all from Nov 2026. Older page layouts are untested.
- The stream fields were read from the first 8 MB of the bundle only.
