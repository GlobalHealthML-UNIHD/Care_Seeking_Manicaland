# Can survey data support machine learning? Code of the thesis

This repository holds the analysis code of my master's thesis *Can survey data support machine learning? An evaluation
framework applied to care seeking in eastern Zimbabwe* (Lukas Fabian Storz, Department of Physics and Astronomy,
Heidelberg University, 2026) and of the two manuscripts that the thesis contains.

The Manicaland cohort is a survey of the population in eastern Zimbabwe. In its tenth round, 2,383 adults told the
interviewers for each of the preceding 24 months whether they had been ill and which care they had used. The thesis
examines how reliable such reports are and which questions they can answer with machine learning: who uses which
source of care when ill, whether there are types of care seekers, and whether other sources delay or replace
biomedical care.

## What is here

| File | Content |
|---|---|
| `thesis_analysis.ipynb` | calculates and shows the tables, figures and numbers of the thesis, in the order of the thesis. Only one comparison in a footnote of Section 3.2 is missing (see *Rules that the thesis does not spell out*) |
| `formulas.py` | most formulas of the thesis as short functions, used by the notebook |
| `dummy_data/` | invented data with all files and columns that the notebook reads |
| `make_dummy_data.py` | the script that wrote the invented data |
| `requirements.txt` | the Python packages and their versions |

The survey data are confidential and not part of this repository. The notebook is stored with its output, so you can
read it without running anything. **The stored output comes from the invented data.** It shows what every step does, but
its numbers say nothing about Zimbabwe. The results with the survey data are printed in the thesis.

`thesis_analysis.ipynb` has twelve parts:

| Part | Thesis |
|---|---|
| 0 | settings and tools |
| 1 | Manuscript 1 (Section 2.2 and Appendix A): reports of diagnoses in four survey rounds |
| 2 to 4 | Manuscript 2 (Section 3.2 and Appendix B): care during illness and before death. The manuscript calls this code *S1 Code* |
| 5 | Section 3.3: clinic records compared with the illness calendar |
| 6 to 11 | Chapters 4 and 5: the machine learning analyses |

To find a number of the thesis, search the notebook for its place in the thesis, for example `Appendix B, Table K` or
`Table 4.4`. The calculation is in the cell directly above the result.

## Quick start

**Only reading?** Open `thesis_analysis.ipynb` here on GitHub. It explains every step before the code.

**Running the code** needs Python 3.12, 3.13 or 3.14. Download this repository (green button *Code*, then *Download
ZIP*, or `git clone`), open a terminal in its folder, create an environment and install the packages.

Windows (PowerShell):

```
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyter lab
```

Linux and macOS:

```
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m jupyter lab
```

If Windows does not know `py`, write `python` or the full path of `python.exe` instead of `py -3.13`. Jupyter opens in
the browser. Open `thesis_analysis.ipynb` and choose *Run*, then *Run All Cells*. With the invented data this takes a
few minutes. On Windows the terminal may meanwhile show messages such as `KeyError: ... joblib_memmapping_folder ...`.
They are about temporary folders and change no result. You can also open the notebook in VS Code and choose `.venv` as
the kernel.

I used Python 3.13 on Windows and on Linux. The code is not tested on macOS. There it needs an Apple processor and
macOS 14 or newer, because torch 2.15.0 exists only for these.

## Invented data or survey data

The first code cell of the notebook decides which data a run uses:

```python
DATA = "dummy"        # "dummy": the invented data, "survey": the real data (only with permission)
```

| | `DATA = "dummy"` | `DATA = "survey"` |
|---|---|---|
| data | folder `dummy_data` | the folder with the survey files (see below) |
| repetitions of the simulations | fewer, to save time | as in the thesis |
| figures | folder `figures_dummy`, marked "invented data" | folder `figures` |
| counts of one to four people | shown | shown as `<5` |

The sentences about results in the notebook describe the survey data. With the invented data the numbers in the tables
therefore differ from the text.

### Using the survey data

**Access.** The data belong to the Manicaland Centre for Public Health Research. The Centre does not make the full
datasets publicly available, because they contain sensitive information, for example on HIV status and treatment.
Researchers can apply for access. The data access page of the Centre
(<https://www.manicalandhivproject.org/data-access.html>) describes the public core dataset, the request form for
further variables, the review of proposals and the data sharing agreement. The thesis lists the variables that a
request for Manuscript 1 should name (*Data availability* in Section 2.2). The questionnaires of all survey rounds are
free to download (<https://www.manicalandhivproject.org/questionnaires.html>). Most columns of the questionnaire files
are named after a question, for example `q709days` after question 709 of R10. Part 5 of the notebook explains the
columns of the clinic records.

**Files.** The notebook expects these files in one folder, with exactly these names:

| Files | Content | First read in |
|---|---|---|
| `r7_ivq.csv`, `r8_ivq.csv`, `r9_ivq.csv`, `r10_ivq.csv` | individual questionnaires | Part 1 |
| `r7_hhq.csv`, `r8_hhq.csv`, `r9_hhq.csv`, `r10_hhq.csv` | household questionnaires | Part 1 |
| `r10_hivresults.csv` | HIV test results | Part 1 |
| `r10_ivq_calendar.csv`, `r10_vaq.csv`, `r10_vaq_calendar.csv` | illness calendars and verbal autopsies | Part 2 |
| `diagnosis_categories.xlsx` | categories of the recorded diagnoses (see below) | Part 3 |
| `data_dictionaries/R10/HerbalRemedies.csv` | names of the herbal remedies | Part 3 |
| `r10_ivq_clinic.csv`, `r10_vaq_clinic.csv` | clinic records | Part 5 |

`HerbalRemedies.csv` lies in the subfolder `data_dictionaries/R10`, all other files lie directly in the folder. The
folder `dummy_data` shows the same layout with invented data. The notebook looks for the folder `survey_data` next to
the folder of this repository (`../survey_data`). If the data are somewhere else, name the folder in the environment
variable `MANICALAND_DATA_DIR` before you start Jupyter:

```
set MANICALAND_DATA_DIR=D:\path\to\the\survey\files          (Windows, command prompt)
$env:MANICALAND_DATA_DIR = "D:\path\to\the\survey\files"     (Windows, PowerShell)
export MANICALAND_DATA_DIR=/path/to/the/survey/files         (Linux and macOS)
```

If the folder does not exist, the run stops with a message. If the workbook with the categories of the diagnoses lies
somewhere else or has another name, give its full path in `MANICALAND_DIAGNOSIS_FILE` in the same way. No path is
written into the code, so a path of your computer cannot get into the repository by mistake.

**The workbook with the categories of the diagnoses.** The questionnaires hold the diagnoses as codes and as free text.
Fixed rules turned them into categories before this code starts, and the workbook holds the result: one row for each
of the 2,309 illness-months with a visit to a clinic or hospital. The rules quote words from the free texts, so they
are not part of this repository. Tables E and T, part 3 of Table V and the rows on hypertension in Table S (Appendix B)
therefore need the workbook in addition to the survey files. Please ask me about it when you have access to the data.

**Run.** Make a copy of the notebook with a name that ends in `_survey.ipynb`, for example
`thesis_analysis_survey.ipynb`. Write `DATA = "survey"` into its first code cell and run all cells. Git ignores such
copies, so results of the survey cannot get into the repository by mistake.

Without the workbook with the diagnoses, *Run All Cells* stops in Part 3. This command, started with the Python of
`.venv`, calculates everything that does not need the workbook:

```
python -m jupyter nbconvert --to notebook --execute --inplace --allow-errors thesis_analysis_survey.ipynb
```

The run takes about 17 minutes if the results of the slowest simulations are already in the folder `cache`. Otherwise
these are calculated first. The complete run took about seven hours on a computer with four cores (Intel Core
i5-7500). The notebook does not check whether the stored results still belong to the data and the settings. To
calculate everything anew, start with an empty folder `cache`.

### Privacy

The survey files contain identifying and sensitive information. The notebook reads only the columns it needs, never
displays a row of a person and shows counts from one to four as `<5`, also where the thesis prints the number. This
does not make results anonymous in every case, because some of these counts follow from the totals of a table. If you
run the code with the survey data, check your data sharing agreement before you share the output.

The file `.gitignore` keeps every file with `_survey` in its name and the folders `figures`, `cache` and
`survey_data` out of the repository. Two things are not protected, because Git stores these files: never run
`thesis_analysis.ipynb` itself with the survey data (use a copy as described above), and never copy the survey files
into `dummy_data`.

## The same numbers in every run

Every step with random numbers has a fixed seed, the starting number of the random number generator. With the packages
in `requirements.txt`, every run therefore gives the same results. With the survey data these are the numbers printed
in the thesis. With the invented data you can compare your run with the output stored in the notebook.

The two manuscripts name the versions of Python and of the packages with which their numbers were first calculated.
This code uses newer versions and gives the same printed numbers.

## AI tools

I developed this code with the AI tools named in Appendix C of the thesis. Section 1.4 of the thesis describes how I
used them.

## Settings of the models

The thesis does not list the settings (hyperparameters) of the models in Chapter 4. They are chosen again in each of
the 50 splits: the settings with the smallest mean log-loss in three inner folds of the training households win.

| Model | Tried | Fixed |
|---|---|---|
| logistic regression | strength of the ridge penalty: `C` = 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3 or 10 | every column is standardised first |
| gradient boosting | learning rate 0.03 or 0.1, depth 1, 2 or 3, 100 or 300 trees | each tree uses a random 80% of the training months, and every leaf holds at least 20 months |
| random forest | each question chooses among 7 or 16 of the 49 columns, and every leaf holds at least 5, 20 or 50 months | 500 trees |
| GRU | nothing | eight numbers in the memory, Adam with learning rate 0.01 and weight decay 0.0001. Training stops after ten rounds without improvement on a fifth of the training households, at the latest after 200 rounds. The predictions of three networks are averaged |

Everything else that can change a result is left at the defaults of scikit-learn and PyTorch.

The 42 parameters of the logistic regression in Section 4.4.2 are:

| Feature | Parameters |
|---|---|
| time before the interview and age | 6 each, as a cubic spline with five evenly spread knots |
| study site | 7 |
| church | 4 |
| education | 3. A missing answer is a category of its own |
| severity of the illness | 2 |
| the nine most frequent symptoms, where *other symptom* counts like a symptom | 9 |
| sex, household assets, ever in a partnership, HIV status and health status | 1 each |

The trees get one column for every answer and the numbers as they are, together 49 columns. The regression behind the
odds ratios has 35 parameters, because age and household assets enter in groups and the time before the interview as a
straight line.

## Rules that the thesis does not spell out

If you calculate the results again from the text of the thesis, you also need these rules. The notebook explains them
where they are used.

**Manuscript 1**

| | Rule |
|---|---|
| age | the completed years since the date of birth and, only if they are missing, the reported age. (Manuscript 2 takes the reported age first.) |
| study site | from the household register, by the number of the person. If a person is not listed there, the site of the household counts (not possible in R8, because its questionnaire does not hold the number of the household) |

**Manuscript 2**

| Table in Appendix B | Rule |
|---|---|
| all intervals | the seed 20261120 alone does not fix the redraws. The code goes through the sites in alphabetical order and through the households of a site in the order of the survey file (`redraw_households_ch3` in `formulas.py`) |
| K, L, P: wealth | a household whose asset score is equal to a cut-point belongs to the lower third |
| K, L, P: education | people who never went to school count as "none or primary" |
| D, K, L, P: church | the individual questionnaire has a separate answer for Seventh-day Adventists only since July 2025, the verbal autopsy form not at all. People with the answer *other* and members of the Zionist and the Mugodhi church belong to the group *Other church*. The forms also record the name of the church after the answer *other*, but this code does not read these free texts. The comparison in the footnote of Section 3.2, which counts some of these people as Apostolic, is therefore not part of this code |
| J: care in the final illness | a missing answer counts as no |
| P: odds ratios | the standard errors for households are multiplied by √(G/(G−1)) for G households |
| S: no help sought | "in the previous year" means a reported time since the illness of at most 365.25 days |
| T: diagnoses | a spiritual or social attribution is not a specific diagnosis. A month with symptoms and such an attribution counts in both rows |
| W: barriers | the answers "not named" and "don't know" both count as not naming the barrier |
| text above Table A: repeated study numbers | the record that comes last in the file counts. The four other rules are: neither record, the first one, both, or both only if the sex or the date of death differs. None of the twelve percentages changes by more than 0.8 points |

**Section 3.3 and Section 4.4.1**

| Where | Rule |
|---|---|
| Table 3.1: pairs of months | months that coincide are paired first, then the others from the earliest on |
| Table 3.1: pairs by chance | the weight of a month is the share of the adults with clinic records who reported biomedical care at this position of the calendar, separately for living and deceased adults |
| Figure 4.4 | the curve is fitted by maximum likelihood for binomial counts, not by least squares |

**Section 4.4.2 (Task 1)**

| Where | Rule |
|---|---|
| test households | the five folds have about the same mix of study sites and of households with no, one or several illness-months |
| second report of care | the month of the last illness is found by counting whole calendar months back from the interview. Manuscript 2 uses the month label of the form, which counts back 30.4375 days for every month |
| null model | `C` keeps the value that was chosen most often on the real reports |
| odds ratios | the standard errors for households keep the small-sample correction of statsmodels |
| Figure 4.6 | the simulated reports follow a regression without a penalty, with the same 42 parameters as the reference regression. The possible gain is the AUC of the log-odds behind the simulated reports minus the AUC of the regression without the interaction that fits their probabilities best. It is calculated without random numbers, for the most recent illness-month of each person. The models keep the settings that were chosen most often. For the depth of the trees only two and three are considered, because a tree with a single question cannot represent an interaction. The random shift of a household is normally distributed, with the standard deviation that fits the real reports best (maximum likelihood) |
| Figure 4.7 | in every split the training households are put in a random order, without regard to the site. The nine symptoms are the same for every number of households. The samples are the first 10, 20, 40 and so on, and `C` is chosen again for each of them. A sample size is left out if more than a tenth of the splits give no AUC. Where the exponent is free, it lies between 0.25 and 2 |

**Section 4.4.3 (Task 2)**

| Where | Rule |
|---|---|
| comparable persons | the symptoms of the two spells of a person are the same if exactly the same symptoms of the list were marked in the first month of both. If *other symptom* was marked, they cannot be compared |
| stricter comparison | the age groups are below 30, 30–44, 45–59 and 60 and above, and the later spell began 1–3, 4–12 or 13–24 months before the interview |
| persons with four or eight spells | the numbers come from a normal approximation of the best test, with the continuum as the null hypothesis |
| Figure 4.10 | the characteristics are not scaled, and *other symptom* is not among the five symptoms. Each clustering is the best of 50 starts (k-means++). A person who is drawn twice counts twice when the clusters are formed and once in the Jaccard similarity. Each data set without types gets 100 redraws instead of 200 |

**Section 4.4.4 (Task 3)**

| Where | Rule |
|---|---|
| the 490 help seekers | everybody who sought biomedical help and gave a time since the illness instead of ticking "more than a year ago". A few of them gave a time of more than a year all the same. For some of them the wait for help is longer than the time since the illness. Both can be true, because the form asks when the person was last ill and not when this illness began |
| days until help | some people gave the same time in days and in weeks. If the days cover at least a week, the longer of the two counts. Manuscript 2 adds them |
| adults without biomedical help (0.77) | only adults whose last illness lay at most 365.25 days back count. Illnesses in the month of the interview count, too |
| comparison of the waits | every site counts by its number of pairs |
| sequence models | only the study sites are spread evenly over the five folds. The ten summaries are the care in the preceding illness-month (four answers), the number of months with each of these four so far, the months since the first illness-month and the months before death. The AUC counts every month with a next illness-month, not one per person. The GRU also sees whether the illness was serious or acute. Without this information, and on average over six sets of random numbers, the GRU is not clearly better either (calculated separately, not part of this code) |

In Sections 4.4.2 to 4.4.4 most intervals redraw only the households that appear in the result, and some redraw all
households of the living or of the deceased adults (`population` in the code). This hardly changes the limits.

## Use and citation

The code has no licence yet. Please ask me before you pass it on or use it in your own work. If you refer to it, please
cite the thesis:

> Lukas Fabian Storz. *Can survey data support machine learning? An evaluation framework applied to care seeking in
> eastern Zimbabwe.* Master's thesis, Department of Physics and Astronomy, Heidelberg University, 2026.
