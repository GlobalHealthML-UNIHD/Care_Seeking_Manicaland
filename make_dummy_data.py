"""Invented input files for the notebook of the thesis. The original data are confidential.

No survey record was used. All people, households and answers are invented.
The script uses questionnaire codes, rounded figures from the thesis and freely chosen numbers.
Run python make_dummy_data.py to write the files again with the same random seed.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# The effects that we built into the invented data. After a large change of the probabilities of illness or care, for
# example of PLATEAU, the limits ILL_SHARE, REPEAT_SHARE, FOUR_SPELLS and SHARES may have to be adjusted, too. The
# script draws the data again until they fit.
RECENT = 0.092  # Probability of a reported illness one month back, before the differences between people.
PLATEAU = 0.27  # Share of RECENT that is left far back in the calendar.
TAU = 2.0  # Months in which the part above the plateau falls to 1/e.
AGREE = 0.95  # Probability that the second report on the last illness agrees with the calendar.
WAIT_MEDIAN = 3  # Median wait for biomedical help in days.
WAIT_SPREAD = 1.12  # Standard deviation of the logarithm of this wait.
APOSTOLIC_FAITH = 2.1  # Members of Apostolic churches: higher log-odds of faith healing.
COUGH_HERBAL = 1.5  # Cough: higher log-odds of herbal remedies.
COUGH_BIOMEDICAL = 0.95  # Cough: lower log-odds of biomedical care (this number is subtracted).
SERIOUS_BIOMEDICAL = 1.1  # Serious illness: higher log-odds of biomedical care.

# Size of the samples
HOUSEHOLDS = 2000  # Households in the full population.
INTERVIEW_HOUSEHOLDS = 420  # Households contributing living adults with calendars in round 10.
EARLY_SAMPLES = {7: 1500, 8: 1300, 9: 1500}  # Number of interviews by earlier round.
EARLY_POOL = 1700  # Additional adults available to fill the earlier samples.
YEARS = {7: 2019, 8: 2021, 9: 2023, 10: 2025}  # Interview year by round.
LIVING = 800  # Living adults with a calendar.
DECLINED = 40  # Adults who declined the interview.
WITHOUT_CALENDAR = 1  # Adults who agreed but have no calendar.
VA_FORMS = 130  # Verbal autopsy questionnaires, including earlier copies.
REPEATED = 2  # Deceased adults with two questionnaires each.
VA_POSITIVE = 44  # Deceased adults selected with HIV.
CLINIC = {"ivq": 90, "vaq": 12}  # Clinic extracts for living adults (ivq) and deceased adults (vaq).
FIRST = pd.Timestamp("2025-03-18")  # First interview date in round 10.
LAST = pd.Timestamp("2025-11-15")  # Last interview date in round 10.

# People
CHURCHES = [4, 5, 6, 21, 2, 7, 8, 9, 10, 12, 13, 15, 17, 20, 1, 97]  # Equally likely church codes.
APOSTOLIC = [9, 10, 12, 13]  # Church codes counted as Apostolic.
FEMALE = 0.56  # Probability of being female.
HIV = 0.17  # Probability of having HIV in the full population.
LAB_TEST = 0.80  # Probability of a recorded lab result among those who agreed to the interview.
PARTNER = 0.72  # Probability of having a partner.
EDUCATION = [0.05, 0.32, 0.48, 0.15]  # Probabilities of education codes 0, 1, 2 and 3.

# Reports of diagnoses
LETTERS = "abcdefghijklmnop"  # Condition letters in column order in rounds 7 and 10.
MIDDLE = "bacedskfjlmnopiq"  # Corresponding letters in rounds 8 and 9, in the same condition order.
# Probability of ever having each diagnosis, in LETTERS order, a to h then i to p.
LIFETIME = [
    0.25, 0.04, 0.006, 0.006, 0.02, 0.006, 0.008, 0.025,
    0.44, 0.026, 0.004, 0.003, 0.075, 0.005, 0.006, 0.009,
]
BEFORE_R7 = 0.80  # Probability of assigning a first diagnosis to 2012–2019, including round 7.
UNKNOWN = 0.006  # Probability of code 98 instead of no when a diagnosis is not reported.
NEVER = 0.04  # Probability of a follow-up answer of never after a yes in rounds 8 and 9.
RECALL = {7: 0.72, 8: 0.58, 9: 0.55, 10: 0.58}  # Reporting probability by round after diagnosis.
MALARIA_RECALL = {7: 0.85, 8: 0.14, 9: 0.032, 10: 0.345}  # Same probability for malaria (letter i).
ACCESS = [0.12, 0.71, 0.17]  # Probabilities of access codes 1, 2 and 9 in question 703.
# Probabilities of a 3 or 5 instead of 6 for questions 704a through 704j, in order.
BARRIERS = [0.32, 0.28, 0.12, 0.21, 0.06, 0.12, 0.08, 0.04, 0.43, 0.14]
TREATMENT = [0.55, 0.14, 0.10, 0.05, 0.02, 0.14]  # Probabilities of codes 1, 2, 3, 4, 8, 99 in 707a.

# Illness in the calendars
MONTHS_BACK = np.arange(24, 0, -1)  # Months before interview or death, oldest first.
MONTH_NAMES = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()  # Labels for months 1 to 12.
FRAILTY_SHAPE = 1.4  # Shape of the gamma distribution of individual illness multipliers.
FRAILTY_MEAN = 1.05  # Mean of the individual multipliers, dimensionless.
CONTINUE = 0.10  # Probability of extending an initially ill month into the next month.
ILL_SHARE = (0.45, 0.55)  # Lower and upper bounds on the fraction of living adults reporting illness.
REPEAT_SHARE = 0.25  # Minimum fraction of those reporting illness who report at least two spells.
FOUR_SPELLS = 20  # Minimum number of living adults with at least four spells.
SERIOUS = 0.22  # Probability that an ill month is serious for a living adult.
ACUTE = [0.07, 0.64]  # Probabilities of severity 1 for minor and serious illness, respectively.
MILD = [0.28, 0.03]  # Probabilities of severity 3 for minor and serious illness, respectively.
# Relative sampling weights by symptom code for living adults. Code 25 means cough.
SYMPTOMS = {6: 45, 1: 30, 25: 22, 12: 18, 98: 15, 2: 15, 8: 12, 16: 10, 14: 9, 11: 7}

# Sources of care
# B biomedical, H herbal remedies, F faith healing, T traditional healer, O other.
# Each site adds a fixed amount to the log-odds of biomedical care.
SITE_EFFECT = {2: -0.4, 3: -0.2, 5: 0.1, 7: 0.25, 8: 0.4, 9: -0.6, 14: 0.5, 15: 0.05}
EFFECT_SD = 0.75  # Standard deviation of each household and person effect in log-odds.
# Lower and upper bounds on the fraction of ill months with each source of care.
SHARES = {
    "B": (0.62, 0.71),
    "H": (0.29, 0.38),
    "F": (0.10, 0.15),
    "T": (0.005, 0.017),
    "O": (0.01, 0.03),
}

# Follow-up questions
# Probabilities of primary, secondary and tertiary care, in order, by questionnaire.
TIERS = {"ivq": [0.73, 0.23, 0.04], "vaq": [0.27, 0.51, 0.22]}
ZERO_VISITS = 0.045  # Probability of zero visits despite a reported facility tier.
PRIVATE = 0.35  # Probability of a private nurse under other care in a verbal autopsy.
# Referral probabilities by source. Biomedical visits have separate faith and traditional referrals.
REFERRAL = {"H": 0.30, "F": 0.10, "T": 0.12, "O": 0.10, "B_faith": 0.03, "B_trad": 0.007}
# Names in the herbal remedy dictionary, keyed by questionnaire code.
REMEDIES = {
    1: "Mulemoni",
    2: "Masumba/Zumbani",
    3: "Befu",
    4: "Tsangamidzi",
    5: "Muti weMugwavha",
    6: "Muti weMugamu",
    98: "Other remedy (specified)",
    99: "Not known",
}
REMEDY_WEIGHTS = dict(zip(REMEDIES, [43, 27, 18, 15, 13, 10, 15, 8]))  # Relative weights in REMEDIES order.
HERB_SOURCE = [0.55, 0.30, 0.10, 0.05]  # Probabilities of source codes 1 to 4 in calQ3A.
PROPHET = [0.62, 0.25, 0.13]  # Probabilities of codes 1 to 3 in the faith healing question calQ5A.

# Questions on the last illness
INTERVIEW_MONTH = 0.06  # Probability of an illness in the interview month.
UNRECORDED = 0.09  # Chance of a missed illness if neither the current nor the past 12 months give one.
REASONS = [0.12, 0.07, 0.06, 0.65, 0.03, 0.07]  # Probabilities of reasons 1, 2, 3, 4, 5, 8 in 711.

# Verbal autopsies
VA_ILL = 0.75  # Fraction of deceased adults with illness in the calendar.
VA_LONG = 0.25  # Fraction of all deceased adults assigned 12 to 24 ill months in total.
VA_SPLIT = 0.55  # Probability of splitting 3 to 23 ill months into two spells.
VA_SERIOUS = (0.25, 0.85)  # Serious illness probabilities at the oldest and newest calendar positions.
# Relative sampling weights by symptom code for deceased adults.
VA_SYMPTOMS = {
    1: 54, 45: 22, 16: 21, 2: 19, 15: 18, 98: 15,
    14: 13, 6: 12, 12: 11, 8: 10, 25: 2, 11: 2,
}
VA_TEST = 0.68  # Probability of a reported HIV test.
CARER = 0.86  # Probability of reporting a carer.
DURATION_UNKNOWN = 0.08  # Probability that the length of the final illness is unknown.

# Clinic records
DOCUMENTED = {"ivq": 0.42, "vaq": 0.80}  # Fraction of extracts selected for documentation by form type.
CLINIC_OVERLAP = 0.15  # Target number of overlaps as a fraction of all extracts of that type.
RECORD_MARKS = [0.22, 0.12, 0.58, 0.04]  # Monthly yes probabilities for dataXQ7A through dataXQ7D.

# Diagnoses
MIN_CASES = 20  # Minimum number of distinct deceased adults per selected diagnosis in Table V.
SECOND_DX = 0.22  # Probability of a second diagnosis from another category in a visit month.
# Each diagnosis maps to its workbook category. The key order also sets the sampling order.
DIAGNOSES = {
    "Hypertension": "Cardiovascular",
    "Stroke": "Cardiovascular",
    "Diabetes": "Diabetes",
    "Cancer": "Cancer",
    "HIV": "HIV",
    "Asthma": "Chronic respiratory",
    "Gastritis": "Gastrointestinal",
    "Diarrhoea": "Gastrointestinal",
    "Acute respiratory infection": "Acute respiratory infection",
    "Malaria": "Malaria",
    "Tuberculosis": "Tuberculosis",
    "Musculoskeletal": "Musculoskeletal",
    "Injury or poisoning": "Injury or poisoning",
    "Mental health": "Mental health",
    "Renal": "Renal",
    "Skin": "Skin",
    "Symptoms only": "Symptoms only",
    "Spiritual or social attribution": "Spiritual or social attribution",
}

DATA = Path(__file__).resolve().parent / "dummy_data"  # Output directory beside this script.
DICTIONARIES = DATA / "data_dictionaries" / "R10"  # Directory for the round 10 remedy dictionary.
rng = np.random.default_rng(20261219)  # One random stream for all files, in generation order.


def write_csv(name, frame, encoding="utf-8"):
    """Write a table without its index and print the number of rows."""
    frame.to_csv(DATA / name, index=False, encoding=encoding, lineterminator="\n")
    print(name, len(frame))


def population():
    """Make households and give each person the same identity and diagnosis history across rounds."""
    sizes = rng.integers(2, 7, HOUSEHOLDS)
    home = np.repeat(np.arange(HOUSEHOLDS), sizes)
    count = len(home)
    # Everyone in a household shares its site and socioeconomic score.
    sites = rng.choice(list(SITE_EFFECT), HOUSEHOLDS)
    scores = rng.random(HOUSEHOLDS).round(4)
    people = pd.DataFrame({
        # Numbers with nine digits. None of them occurs in the survey, not even by chance.
        "idnr": (930000001 + np.arange(count)).astype(str),
        "hhmem_key": (940000001 + np.arange(count)).astype(str),
        "hhkey": (950000001 + home).astype(str),
        "site": sites[home],
        "ses": scores[home],
        "age": rng.integers(15, 95, count),
        "sex": np.where(rng.random(count) < FEMALE, 2, 1),  # 2 female, 1 male
        "church": rng.choice(CHURCHES, count),
        "education": rng.choice(4, count, p=EDUCATION),
        "hiv": (rng.random(count) < HIV).astype(int),  # 1 positive, 0 negative
        "partner": np.where(rng.random(count) < PARTNER, 1, 2),  # 1 yes, 2 no
        "lastmonthnights": rng.integers(4, 31, count),
    })
    # Only the first two members must be at least 15.
    younger = people.groupby("hhkey").cumcount() >= 2
    people.loc[younger, "age"] = rng.integers(0, 40, younger.sum())
    for letter, prevalence in zip(LETTERS, LIFETIME):
        early = rng.random(count) < BEFORE_R7
        early_year = rng.integers(2012, 2020, count)
        late_year = rng.integers(2020, 2026, count)
        onset = np.where(early, early_year, late_year)
        people[letter] = np.where(rng.random(count) < prevalence, onset, 0)
    people.loc[people.sex == 1, "m"] = 0  # No diagnosis m for men. Zero means no diagnosis.
    return people


def cohorts(people):
    """Select the round 10 participants and assign interview dates or dates of death."""
    member = people.groupby("hhkey").cumcount()
    first = people[member == 0]
    second = people[member == 1]
    end = INTERVIEW_HOUSEHOLDS + WITHOUT_CALENDAR + DECLINED
    living = pd.concat([
        first.iloc[:INTERVIEW_HOUSEHOLDS],
        second.iloc[:LIVING - INTERVIEW_HOUSEHOLDS],
        first.iloc[INTERVIEW_HOUSEHOLDS:end],
    ], ignore_index=True)
    living["instanceid"] = "iv-" + living.idnr
    days = rng.integers(0, (LAST - FIRST).days + 1, len(living))
    days[:2] = [0, (LAST - FIRST).days]  # Include both ends of the interview period.
    living["date"] = FIRST + pd.to_timedelta(days, unit="D")

    # Use other households and include enough adults with HIV for Table V.
    candidates = first[(first.age >= 20) & ~first.hhkey.isin(living.hhkey)]
    negative_count = VA_FORMS - REPEATED - VA_POSITIVE
    dead = pd.concat([
        candidates[candidates.hiv == 1].iloc[:VA_POSITIVE],
        candidates[candidates.hiv == 0].iloc[:negative_count],
    ], ignore_index=True)
    dead["instanceid"] = "va-" + dead.idnr
    dates = pd.date_range("2022-01-01", "2025-02-01", freq="MS")
    dead["date"] = rng.permutation(np.resize(dates.to_numpy(), len(dead)))
    dead["age"] -= 2025 - dead.date.dt.year
    return living, dead


def diagnosis_dates(years, reported):
    """Write each reported year as either a year alone or a date in January."""
    dates = []
    for year, valid in zip(years, reported):
        if not valid:
            dates.append("")
        elif rng.random() < 0.5:
            dates.append(str(year))
        else:
            dates.append(f"1-Jan-{year % 100:02d}")
    return dates


def conditions(people, round_no):
    """Make the diagnosis answers using only diagnoses up to the interview year."""
    middle = round_no in (8, 9)
    prefix = "Q" if round_no == 9 else "q"
    question = prefix + ("705" if round_no == 10 else "701")
    codes = MIDDLE if middle else LETTERS
    fields = {}
    count = len(people)
    for letter, code in zip(LETTERS, codes):
        years = people[letter].to_numpy()
        recall = MALARIA_RECALL if letter == "i" else RECALL
        diagnosed = (years > 0) & (years <= YEARS[round_no])
        yes = diagnosed & (rng.random(count) < recall[round_no])
        if round_no == 7 and letter == "o":
            # Round 7 uses free text here and skips the coded answers.
            fields["q701o"] = np.where(yes, rng.choice(["cancer", "breast"], count), "")
            continue

        # Draw a full column before masking it, including rows that will be blank.
        other = np.where(rng.random(count) < UNKNOWN, 98, 2)  # 98 not known, 2 no
        fields[question + code] = np.where(yes, 1, other)  # 1 yes
        if middle:
            never = yes & (rng.random(count) < NEVER)
            fields[prefix + "702" + code + "never"] = np.where(never, "99", "")
            yes &= ~never  # Code 99 means never. Skip the remaining answers for these people.
            access = rng.choice(["1", "2", "9"], count, p=ACCESS)
            fields[prefix + "703" + code] = np.where(yes, access, "")
        if (middle and letter == "i") or (round_no == 10 and letter in "ai"):
            name = prefix + ("702" if middle else "706") + code
            fields[name] = diagnosis_dates(years, yes)
    return fields


def interviews(people, round_no):
    """Make the common interview columns and the extra columns used in each round."""
    age = people.age - (2025 - YEARS[round_no])
    frame = pd.DataFrame({
        "idnr": people.idnr,
        "hhmem_key": people.hhmem_key,
        "dobage": age,
        "q204": age,
        "q202": people.sex,
        **conditions(people, round_no),
    })
    if round_no != 8:
        frame["hhkey"] = people.hhkey
    if round_no == 7:
        frame["hivfinalresult"] = np.where(people.hiv == 1, 1, 2)  # 1 positive, 2 negative
    if round_no in (8, 9):
        frame[f"r{round_no}hiv"] = people.hiv
    return frame


def earlier_rounds(people, living, dead):
    """Write the household rosters and interviews for rounds 7, 8 and 9."""
    # Omit some households and keep others on the roster even if nobody is interviewed.
    roster = people[people.hhkey.astype(int) % 7 != 0]
    available = roster[~roster.idnr.isin(dead.idnr)]
    returning = available[available.idnr.isin(living.idnr)]
    others = available[~available.idnr.isin(living.idnr) & (available.age >= 21)]
    extra = others.iloc[rng.choice(len(others), EARLY_POOL, replace=False)]
    for round_no, size in EARLY_SAMPLES.items():
        minimum_age = 15 + 2025 - YEARS[round_no]
        repeat = returning[returning.age >= minimum_age]
        selected = rng.choice(len(extra), size - len(repeat), replace=False)
        sample = pd.concat([repeat, extra.iloc[selected]])
        write_csv(f"r{round_no}_hhq.csv", roster[["hhmem_key", "hhkey", "site"]])
        write_csv(f"r{round_no}_ivq.csv", interviews(sample, round_no))


def spell_starts(ill):
    """Mark each ill month that has no ill month immediately before it."""
    before_calendar = np.zeros(len(ill), dtype=bool)
    previous = np.column_stack([before_calendar, ill[:, :-1]])
    return ill & ~previous


def living_illness():
    """Make 24 monthly illness indicators for each living adult with a calendar."""
    # The recall curve starts at RECENT and approaches RECENT times PLATEAU.
    decay = np.exp(-(MONTHS_BACK - 1) / TAU)
    rate = RECENT * (PLATEAU + (1 - PLATEAU) * decay)

    # Redraw all calendars until there are enough separate spells for Part 9 and the share ill fits.
    while True:
        # Each person keeps the same illness multiplier throughout the calendar.
        frailty = rng.gamma(FRAILTY_SHAPE, FRAILTY_MEAN / FRAILTY_SHAPE, (LIVING, 1))
        ill = rng.random((LIVING, 24)) < rate * frailty

        # Extend spells in one step so an extension cannot itself trigger another extension.
        continues = rng.random((LIVING, 23)) < CONTINUE
        ill[:, 1:] |= ill[:, :-1] & continues

        spells = spell_starts(ill).sum(axis=1)
        sick = (spells > 0).sum()
        share_ok = ILL_SHARE[0] <= sick / LIVING <= ILL_SHARE[1]
        enough_repeats = (spells >= 2).sum() >= REPEAT_SHARE * sick
        enough_long_histories = (spells >= 4).sum() >= FOUR_SPELLS
        if share_ok and enough_repeats and enough_long_histories:
            return ill


def final_illness(count):
    """Make calendars ending in illness for some deceased adults, sometimes with a separate earlier spell."""
    ill = np.zeros((count, 24), dtype=bool)
    selected = rng.permutation(count)[:round(VA_ILL * count)]
    for j, i in enumerate(selected):
        if j < round(VA_LONG * count):
            length = rng.integers(12, 25)
        else:
            length = rng.integers(1, 12)
        terminal = length

        # A split needs room for a healthy gap. Keep the total number of ill months fixed.
        if 3 <= length < 24 and rng.random() < VA_SPLIT:
            terminal = rng.integers(1, length)
            gap = rng.integers(1, 25 - length)
            ill[i, -length - gap:-terminal - gap] = True
        ill[i, -terminal:] = True
    return ill


def paired_starts(ill):
    """Find the two latest spell starts for each person with at least two spells."""
    starts = spell_starts(ill)
    # Care choices are stored only for ill months, in person and then month order.
    positions = np.flatnonzero(starts[ill])
    counts = starts.sum(axis=1)
    last = np.cumsum(counts)[counts >= 2] - 1
    return positions[last - 1], positions[last]


def repeated_choice(use, pairs):
    """Check whether Cohen's kappa for care at the two spell starts lies between 0.15 and 0.50."""
    first = use[pairs[0]]
    last = use[pairs[1]]
    chance = first.mean() * last.mean() + (1 - first.mean()) * (1 - last.mean())
    kappa = ((first == last).mean() - chance) / (1 - chance)
    return 0.15 <= kappa <= 0.50


def care_choices(people, ill, serious, severity, cough, living):
    """Choose sources for each ill month, allowing a person to use more than one source."""
    person = np.nonzero(ill)[0]
    home, keys = pd.factorize(people.hhkey)
    female = people.sex.to_numpy()[person] == 2
    age = people.age.to_numpy()[person]
    apostolic = people.church.isin(APOSTOLIC).to_numpy()[person]
    site = people.site.map(SITE_EFFECT).to_numpy()[person]
    pairs = paired_starts(ill)

    def source(name, score):
        """Draw use of one source with household and person effects shared across months."""
        low, high = SHARES[name]
        # Redraw this source until its share fits and, for living adults using H, F or B, so does kappa.
        while True:
            household = rng.normal(0, EFFECT_SD, len(keys))
            effect = household[home] + rng.normal(0, EFFECT_SD, len(people))
            probability = 1 / (1 + np.exp(-score - effect[person]))
            use = rng.random(len(person)) < probability
            if low <= use.mean() <= high:
                if not living or name in ("T", "O") or repeated_choice(use, pairs):
                    return use

    herbal = -1.05 + COUGH_HERBAL * cough + 0.45 * female - 0.32 * (3 - severity)
    h = source("H", herbal)
    f = source("F", -2.95 + APOSTOLIC_FAITH * apostolic)
    t = source("T", -5.15)
    o = source("O", -4.45)
    # Biomedical care comes last because its log-odds depend on the other four choices.
    baseline = 1.10 if living else 0.30
    biomedical = baseline + SERIOUS_BIOMEDICAL * serious + 0.6 * (severity == 1) + 0.015 * (age - 45)
    biomedical = biomedical + 0.5 * female - cough * COUGH_BIOMEDICAL + site
    b = source("B", biomedical - 1.25 * (h | f | t | o))
    return b, h, f, t, o


def draw_codes(weights):
    """Draw one to three distinct symptom or remedy codes using their relative weights."""
    probabilities = np.array(list(weights.values()), dtype=float)
    count = rng.integers(1, 4)
    return rng.choice(list(weights), count, replace=False, p=probabilities / probabilities.sum())


def yes_no(value):
    """Encode yes as 1 and no as 2."""
    return 1 if value else 2


def follow_up(kind, b, h, f, t, o):
    """Make the follow-up answers for the sources used in one ill month."""
    row = {
        "calQ3": yes_no(h),
        "calQ4": 0,  # Self-sourced care, no facility tier.
        "calQ5": yes_no(f),
        "calQ6": yes_no(t),
        "calQ7": yes_no(o),
    }
    if b:
        row["calQ4"] = rng.choice([1, 2, 3], p=TIERS[kind])
        row["calQ4A"] = 0 if rng.random() < ZERO_VISITS else 1 + rng.poisson(0.5)
        # A reported tier can have zero visits. Only actual visits allow referrals.
        if row["calQ4A"]:
            row["calQ4E"] = yes_no(rng.random() < REFERRAL["B_faith"])
            row["calQ4F"] = yes_no(rng.random() < REFERRAL["B_trad"])
    if h:
        row["calQ3A"] = rng.choice([1, 2, 3, 4], p=HERB_SOURCE)
        row["calQ3C"] = " ".join(map(str, draw_codes(REMEDY_WEIGHTS)))
        row["calQ3D"] = yes_no(rng.random() < REFERRAL["H"])
    if f:
        row["calQ5A"] = rng.choice([1, 2, 3], p=PROPHET)
        row["calQ5D"] = yes_no(rng.random() < REFERRAL["F"])
    if t:
        row["calQ6C"] = yes_no(rng.random() < REFERRAL["T"])
    if o:
        row["calQ7C"] = yes_no(rng.random() < REFERRAL["O"])
        private = kind == "vaq" and rng.random() < PRIVATE
        row["calQ7A1"] = "private nurse" if private else "home treatment"
    return row


def calendar_rows(people):
    """Make 24 rows per form, oldest first, with good health and blank follow-up answers."""
    fields = "calQ2A calQ2B calQ3 calQ3A calQ3C calQ3D calQ4 calQ4A calQ4E calQ4F".split()
    fields += "calQ5 calQ5A calQ5D calQ6 calQ6C calQ7 calQ7C".split()
    fields += [f"calQ7{letter}{k}" for letter in "AB" for k in range(1, 4)]
    rows = []
    for form, date in zip(people.instanceid, people.date):
        for position, lag in enumerate(MONTHS_BACK, 1):
            # The electronic form counts back in steps of 30.4375 days.
            month_date = date - pd.Timedelta(days=30.4375 * lag)
            label = f"{month_date.year}-{MONTH_NAMES[month_date.month - 1]}"
            rows.append({
                "PARENT_KEY": form,
                "calendarMonthRepeatPosition": position,
                "month_year": label,
                "calQ2": 3,  # Good health.
                **dict.fromkeys(fields, ""),
            })
    return rows


def calendar(people, ill, kind):
    """Fill the ill months with severity, symptoms, care choices and follow-up answers."""
    living = kind == "ivq"
    person, month = np.nonzero(ill)
    risk = SERIOUS if living else np.linspace(*VA_SERIOUS, 24)[month]
    serious = (rng.random(len(person)) < risk).astype(int)

    # Use opposite tails of the same draw for acute (1) and mild (3), with 2 in between.
    draw = rng.random(len(person))
    acute = draw < np.take(ACUTE, serious)
    mild = draw > 1 - np.take(MILD, serious)
    severity = np.select([acute, mild], [1, 3], 2)

    weights = SYMPTOMS if living else VA_SYMPTOMS
    symptoms = [draw_codes(weights) for _ in person]
    cough = np.array([25 in codes for codes in symptoms])
    care = care_choices(people, ill, serious, severity, cough, living)

    rows = calendar_rows(people)
    for j, choices in enumerate(zip(*care)):
        row = rows[24 * person[j] + month[j]]
        row["calQ2"] = 2 - serious[j]  # 1 seriously ill, 2 minor ailments
        row["calQ2A"] = " ".join(map(str, symptoms[j]))
        row["calQ2B"] = severity[j]
        row.update(follow_up(kind, *choices))
    return pd.DataFrame(rows)


def days_since_illness(date, lag):
    """Find the days since the last illness, or return None if it was more than a year ago."""
    if rng.random() < INTERVIEW_MONTH:
        return rng.integers(date.day)
    if lag <= 12:
        # Use the 15th of the last ill month as the day of the last illness.
        last_ill = (date.to_period("M") - int(lag)).start_time + pd.Timedelta(days=14)
        return min(365, (date - last_ill).days)
    if rng.random() < UNRECORDED:
        return rng.integers(31, 366)
    return None


def recent_illness(date, history):
    """Make the second report of the last illness and the wait for biomedical help."""
    row = {
        "q709morethanayear": "",
        "q709days": "",
        "q709weeks": "",
        "q710didnotseekassistance": "",
        "q710days": "",
        "q710weeks": "",
        "q711": "",
    }
    sick = history[history.calQ2 != 3]
    lag = 25 - sick.calendarMonthRepeatPosition.iloc[-1] if len(sick) else 25
    days = days_since_illness(date, lag)
    if days is None:
        row["q709morethanayear"] = 97  # More than a year ago.
        return row

    row["q709weeks"], row["q709days"] = divmod(days, 7)
    # Start with the last reported tier if available within a year, otherwise toss a fair coin.
    sought = sick.calQ4.iloc[-1] > 0 if lag <= 12 else rng.random() < 0.5
    if rng.random() > AGREE:
        sought = not sought
    if sought:
        wait = min(days, round(rng.lognormal(np.log(WAIT_MEDIAN), WAIT_SPREAD)))
        row["q710weeks"], row["q710days"] = divmod(wait, 7)
    else:
        row["q710didnotseekassistance"] = 97  # Did not seek assistance.
        row["q711"] = rng.choice([1, 2, 3, 4, 5, 8], p=REASONS)
    return row


def living_forms(people, cal):
    """Write round 10 interviews and HIV results for living adults."""
    frame = interviews(people, 10).rename(columns={"hhmem_key": "hhmemkey"})
    frame["instanceid"] = people.instanceid
    frame["current_date"] = people.date.dt.strftime("%Y-%m-%d")
    frame["q101"] = np.where(people.index < LIVING + WITHOUT_CALENDAR, 1, 2)  # 1 agreed, 2 declined
    frame["q206"] = np.where(people.education == 0, 99, 1)
    frame["q208"] = people.education
    frame["q213"] = people.church
    frame["q216"] = people.partner
    # Draw full columns even for people whose answers will be blanked out below.
    for letter, rate in zip("abcdefghij", BARRIERS):
        barrier = rng.random(len(people)) < rate
        frame["q704" + letter] = np.where(barrier, rng.choice([3, 5], len(people)), 6)
    frame["q704e"] = np.where(people.sex == 1, frame.q704e.astype(str), "")
    treatment = rng.choice(["1", "2", "3", "4", "8", "99"], len(people), p=TREATMENT)
    frame["q707a"] = np.where(frame.q705a == 1, treatment, "")

    module = []
    for i in range(LIVING):
        history = cal.iloc[i * 24:(i + 1) * 24]
        module.append(recent_illness(people.date.iloc[i], history))
    frame = frame.join(pd.DataFrame(module).astype(str))
    metadata = ["idnr", "hhkey", "hhmemkey", "instanceid", "current_date", "q101"]
    answers = frame.columns.difference(metadata)
    frame[answers] = frame[answers].astype(str).where(frame.q101 == 1, "")
    write_csv("r10_ivq.csv", frame)

    agreed = people.iloc[:LIVING + WITHOUT_CALENDAR]
    lab = np.where(rng.random(len(agreed)) < LAB_TEST, agreed.hiv.astype(str), "")
    results = pd.DataFrame({"idnr": agreed.idnr, "r10hiv": agreed.hiv, "r10_hivfinalresult": lab})
    write_csv("r10_hivresults.csv", results)


def age_unknown(index):
    """Nobody knows the age of a few deceased adults."""
    return index % 100 == 50


def autopsy_row(person, history, illness, index, versions):
    """Make one verbal autopsy questionnaire from the person's final calendar."""
    tested = rng.random() < VA_TEST
    known = rng.random() >= DURATION_UNKNOWN
    # Count consecutive ill months backwards from death, stopping at the first healthy month.
    terminal = int(np.cumprod(illness[::-1]).sum())
    birth = person.date - pd.DateOffset(years=person.age, months=3)
    # Approximate both questions on healers and faith healing using the whole calendar.
    healers = (history.calQ3 == 1).any() or (history.calQ6 == 1).any()
    faith = (history.calQ5 == 1).any()
    return {
        "instanceid": person.instanceid,
        "idnr": person.idnr,
        "hhkey": person.hhkey,
        "hhmemkey": person.hhmem_key,
        "site": person.site,
        "q206": person.sex,
        "q208": "" if age_unknown(index) else birth.date().isoformat(),
        "q209": person.education,
        "q212": person.church,
        "q215": rng.integers(1, 5) if person.partner == 1 else 5,
        "q216": person.date.date().isoformat(),
        "q217": "" if age_unknown(index) else person.age,
        "q302": rng.choice([1, 2, 3, 4, 5, 8]),
        "q303months": terminal if known else "",
        "q303weeks": rng.integers(0, 4) if known else "",
        "q303days": rng.integers(0, 7) if known else "",
        "q303dontknow": "" if known else 98,  # 98 not known
        "q305c": yes_no(rng.random() < CARER),
        "q308": yes_no(tested),
        "q310": yes_no(person.hiv) if tested else "",
        "q329ereceived": yes_no(healers),
        "q329freceived": yes_no(faith),
        "formversion": versions[index % len(versions)],
        "submitterid": rng.choice([1, 2]),
    }


def verbal_autopsies(people, cal, ill):
    """Write the verbal autopsy forms and calendars, including earlier copies."""
    versions = ["20250318090000", "2025-03-19T10:00:00", "20250217080000", "2.02503E+13"]
    rows = []
    for i, person in enumerate(people.itertuples()):
        history = cal.iloc[i * 24:(i + 1) * 24]
        rows.append(autopsy_row(person, history, ill[i], i, versions))

    # A few deceased adults have a second, earlier questionnaire. The notebook keeps the last
    # record (Part 2), so only that record gets clinic records and diagnoses.
    forms = pd.DataFrame(rows)
    early = forms.iloc[:REPEATED].copy()
    early["instanceid"] += "-early"
    earlier = cal.iloc[:24 * REPEATED].copy()
    earlier["PARENT_KEY"] += "-early"
    write_csv("r10_vaq.csv", pd.concat([early, forms]))
    write_csv("r10_vaq_calendar.csv", pd.concat([earlier, cal]))


def visits(cal):
    """Select months with a reported facility tier and at least one visit."""
    facility = cal[cal.calQ4.isin([1, 2, 3])]
    return facility[facility.calQ4A > 0]


def autopsy_calendar(dead):
    """Make final calendars with enough distinct visitors with HIV for Table V."""
    positive = dead.loc[dead.hiv == 1, "instanceid"]
    # Redraw all final illnesses and care choices until enough adults with HIV have a visit.
    while True:
        ill = final_illness(len(dead))
        cal = calendar(dead, ill, "vaq")
        visitors = visits(cal).PARENT_KEY.unique()
        if positive.isin(visitors).sum() >= MIN_CASES:
            return ill, cal


def clinic_months(history, overlap):
    """Choose up to two months without reported biomedical care and optionally one with it."""
    biomedical = history.calQ4.isin([1, 2, 3])
    different = history.index[~biomedical]
    chosen = set(rng.choice(different, min(2, len(different)), replace=False))
    if overlap:
        chosen.add(rng.choice(history.index[biomedical]))
    return chosen


def clinic_record(history, documented, kind, person_id, index):
    """Make one clinic extract with notes and 24 sets of monthly fields."""
    record = {
        "IDNR": person_id,
        "extractionRecordsFound": 1,
        "notes": "visit noted" if index >= 3 else "visit|noted",
    }
    for k, month in enumerate(history.itertuples(), 1):
        sick = month.Index in documented
        record[f"month_year{k}"] = month.month_year
        record[f"dataXQ2{k}"] = rng.choice([1, 2]) if sick else 3
        record[f"dataXQ4{k}"] = rng.choice([1, 2, 3], p=TIERS[kind]) if sick else ""
        # These four marks are filled in even for months without a documented illness.
        for letter, rate in zip("ABCD", RECORD_MARKS):
            record[f"dataXQ7{letter}{k}"] = yes_no(rng.random() < rate)
    return record


def clinic_extract(people, cal, kind):
    """Write clinic extracts alternating between forms with and without reported biomedical care."""
    count = CLINIC[kind]
    with_care = cal.loc[cal.calQ4.isin([1, 2, 3]), "PARENT_KEY"].unique()
    without_care = people.loc[~people.instanceid.isin(with_care), "instanceid"]
    selected_with = rng.choice(with_care, count // 2, replace=False)
    selected_without = rng.choice(without_care, count // 2, replace=False)
    forms = np.column_stack([selected_with, selected_without]).ravel()
    ids = people.set_index("instanceid").idnr
    records = []
    for i, form in enumerate(forms):
        history = cal[cal.PARENT_KEY == form]
        overlap = i % 2 == 0 and i // 2 < round(count * CLINIC_OVERLAP)
        documented = set()
        if i < round(count * DOCUMENTED[kind]):
            documented = clinic_months(history, overlap)
        records.append(clinic_record(history, documented, kind, ids[form], i))

    # Break the first three notes after CSV quoting. Only the rejoined lines have the full field count.
    text = pd.DataFrame(records).to_csv(index=False, lineterminator="\n")
    name = f"r10_{kind}_clinic.csv"
    (DATA / name).write_bytes(text.replace("visit|noted", "visit\nnoted").encode("utf-8"))
    print(name, len(records))


def table_cases(months, positive):
    """Reserve one visit month per person for at least 20 people per Table V diagnosis."""
    assigned = {}
    for term in ["HIV", "Hypertension", "Diabetes", "Stroke", "Cancer"]:
        available = months[~months.index.isin(assigned)]
        if term == "HIV":
            available = available[available.PARENT_KEY.isin(positive)]
        by_form = available.groupby("PARENT_KEY").groups
        for key in rng.choice(list(by_form), MIN_CASES, replace=False):
            assigned[rng.choice(by_form[key])] = term
    return assigned


def diagnoses(people, cal, kind):
    """Make one or two diagnoses and their categories for each month with a visit."""
    months = visits(cal)
    positive = set(people.loc[people.hiv == 1, "instanceid"])
    assigned = {}
    if kind == "vaq":
        assigned = table_cases(months, positive)

    rows = []
    for month in months.itertuples():
        key = month.PARENT_KEY
        choices = [term for term in DIAGNOSES if term != "HIV" or key in positive]
        if month.Index in assigned:
            first = assigned[month.Index]
        else:
            first = rng.choice(choices)
        terms = [first]
        if rng.random() < SECOND_DX:
            others = [term for term in choices if DIAGNOSES[term] != DIAGNOSES[first]]
            terms.append(rng.choice(others))
        rows.append({
            "Calendar ID": f"{key} / [position {month.calendarMonthRepeatPosition}]",
            "Extracted disease": "; ".join(terms),
            "Category": "; ".join(DIAGNOSES[term] for term in terms),
        })
    return pd.DataFrame(rows)


def dictionaries():
    """Write the herbal remedy codes and names in the questionnaire's CSV encoding."""
    remedies = pd.DataFrame(REMEDIES.items(), columns=["herbalRemediesCode", "herbalRemedies"])
    write_csv("data_dictionaries/R10/HerbalRemedies.csv", remedies, "cp1252")


def main():
    """Write all invented input files in the order used by the shared random generator."""
    DICTIONARIES.mkdir(parents=True, exist_ok=True)
    people = population()
    living, dead = cohorts(people)
    earlier_rounds(people, living, dead)

    # In the round 10 roster, use age at death and zero nights at home for deceased adults.
    people.loc[people.idnr.isin(dead.idnr), "lastmonthnights"] = 0
    # The register has the code 98 if the age is not known.
    ages = dead.age.where(~age_unknown(np.arange(len(dead))), 98)
    age_at_death = people.idnr.map(pd.Series(ages.to_numpy(), index=dead.idnr))
    people["age"] = age_at_death.fillna(people.age).astype(int)
    write_csv("r10_hhq.csv", people[["hhmem_key", "hhkey", "site", "ses", "age", "lastmonthnights"]])

    adults = living.iloc[:LIVING]
    iv = calendar(adults, living_illness(), "ivq")
    living_forms(living, iv)
    write_csv("r10_ivq_calendar.csv", iv)
    ill, va = autopsy_calendar(dead)
    verbal_autopsies(dead, va, ill)
    dictionaries()

    with pd.ExcelWriter(DATA / "diagnosis_categories.xlsx", engine="openpyxl") as writer:
        total = 0
        for kind, persons, cal in [("ivq", adults, iv), ("vaq", dead, va)]:
            clinic_extract(persons, cal, kind)
            diagnoses_frame = diagnoses(persons, cal, kind)
            diagnoses_frame.to_excel(writer, sheet_name=kind.upper(), index=False)
            total += len(diagnoses_frame)
    print("diagnosis_categories.xlsx", total)


if __name__ == "__main__":
    main()
