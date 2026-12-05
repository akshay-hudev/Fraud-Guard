export const REPO_URL = "https://github.com/akshay-hudev/Fraud-Guard";
export const TAG_URL = `${REPO_URL}/tree/hiss-submission-v2`;
export const RESEARCH_URL = `${REPO_URL}/tree/main/research`;
export const SAMPLE_HOLDOUT = "/samples/providers_holdout.csv";
export const SAMPLE_SHIFTED = "/samples/providers_shifted.csv";

export const pct = (x: number, digits = 1) => `${(x * 100).toFixed(digits)}%`;
export const num = (x: number, digits = 3) => x.toFixed(digits);
