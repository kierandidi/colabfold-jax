"""The letter chai-lab hands ESM2 for a non-standard residue code.

chai_lab 0.6.1 builds ESM2's input from its entity sequence (data/dataset/embeddings/esm.py:141-156,
all_atom_entity_data.py:84-87), where each residue is _get_protein_only_residue_token
(data/parsing/structure/sequence.py:55-72): gemmi.find_tabulated_residue(name).one_letter_code, upper-cased, when it is
one of the twenty amino acids, else X. This table is that function run over every code in the CCD (48,965 entries)
under gemmi 0.6.5, chai-lab's pin (gemmi~=0.6.3): the 130 non-standard codes that get a letter. Every other code -- a
cap such as ACE or NH2, UNK, and the ~800 codes gemmi does not tabulate (HY3, ...) -- reads X, however the CCD names its
parent. The same table as colabfold-cpp's chaiEsmLetters (featurise/af3_extras.h).
"""

CHAI_ESM_LETTERS = {
    '0AF': 'W', '0TD': 'D', '1MA': 'A', '1MG': 'G', '2MA': 'A', '2MG': 'G', '4OC': 'C', '5CM': 'C', '6MZ': 'A',
    '7MG': 'G', '8OG': 'G', 'A': 'A', 'ABA': 'A', 'AGM': 'R', 'AIB': 'A', 'ALC': 'A', 'ALY': 'K', 'B3E': 'E',
    'BFD': 'D', 'BMT': 'T', 'C': 'C', 'CAF': 'C', 'CAS': 'C', 'CBR': 'C', 'CCC': 'C', 'CGU': 'E', 'CIR': 'R',
    'CME': 'C', 'CR2': 'G', 'CR8': 'H', 'CRF': 'T', 'CRO': 'T', 'CRQ': 'Q', 'CSD': 'C', 'CSH': 'S', 'CSO': 'C',
    'CSS': 'C', 'CSX': 'C', 'CXM': 'M', 'DA': 'A', 'DAB': 'A', 'DAL': 'A', 'DAR': 'R', 'DAS': 'D', 'DC': 'C',
    'DCY': 'C', 'DG': 'G', 'DGL': 'E', 'DGN': 'Q', 'DHA': 'S', 'DHI': 'H', 'DI': 'I', 'DIL': 'I', 'DLE': 'L',
    'DLY': 'K', 'DN': 'N', 'DOC': 'C', 'DPN': 'F', 'DPR': 'P', 'DSG': 'N', 'DSN': 'S', 'DT': 'T', 'DTH': 'T',
    'DTR': 'W', 'DTY': 'Y', 'DVA': 'V', 'FGA': 'E', 'FME': 'M', 'FVA': 'V', 'G': 'G', 'GDP': 'G', 'GHP': 'G',
    'GL3': 'G', 'GYS': 'S', 'HIC': 'H', 'HYP': 'P', 'I': 'I', 'IAS': 'D', 'KCX': 'K', 'KPI': 'K', 'LLP': 'K',
    'M2G': 'G', 'M3L': 'K', 'MA6': 'A', 'MAA': 'A', 'MDO': 'A', 'MEA': 'F', 'MED': 'M', 'MEN': 'N', 'MEQ': 'Q',
    'MHO': 'M', 'MHS': 'H', 'MIA': 'A', 'MK8': 'L', 'MLE': 'L', 'MLY': 'K', 'MLZ': 'K', 'MSE': 'M', 'MVA': 'V',
    'N': 'N', 'NEP': 'H', 'NLE': 'L', 'NRQ': 'M', 'OAS': 'S', 'OCS': 'C', 'OMC': 'C', 'OMG': 'G', 'OMY': 'Y',
    'ORN': 'A', 'PCA': 'E', 'PHD': 'D', 'PHI': 'F', 'PHL': 'F', 'PTR': 'Y', 'SAC': 'S', 'SAR': 'G', 'SCH': 'C',
    'SCY': 'C', 'SEP': 'S', 'SMC': 'C', 'SME': 'M', 'SNC': 'C', 'SNN': 'N', 'TOX': 'W', 'TPO': 'T', 'TPQ': 'Y',
    'TRQ': 'W', 'TRY': 'W', 'TYS': 'Y', 'YCM': 'C',
}


def esm_letter(code: str) -> str:
  """chai-lab's ESM2 letter for a modified residue's CCD code: the table's letter, else X."""
  return CHAI_ESM_LETTERS.get(code, 'X')
