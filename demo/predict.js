// Runs the trained model in the browser, with no libraries.
// The same steps as src/features.py and LightGBM, written out by hand.
(() => {
  const M = globalThis.MODEL;
  const MEDS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
    "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide",
    "insulin", "glyburide-metformin", "glipizide-metformin",
    "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone",
  ];

  function diagnosisGroup(code) {
    if (code === "Unknown") return "Unknown";
    if (/^[VE]/.test(code)) return "Other";
    if (code.startsWith("250")) return "Diabetes";
    const n = parseFloat(code), whole = Math.floor(n);
    if ((n >= 390 && n < 460) || whole === 785) return "Circulatory";
    if ((n >= 460 && n < 520) || whole === 786) return "Respiratory";
    if ((n >= 520 && n < 580) || whole === 787) return "Digestive";
    if ((n >= 580 && n < 630) || whole === 788) return "Genitourinary";
    if (n >= 140 && n < 240) return "Neoplasms";
    if (n >= 710 && n < 740) return "Musculoskeletal";
    if (n >= 800 && n < 1000) return "Injury";
    return "Other";
  }

  function addFeatures(record) {
    const meds = MEDS.filter(m => m in record).map(m => record[m]);
    return {
      ...record,
      age_num: parseInt(record.age.slice(1), 10) + 5,
      total_prior_visits: record.number_outpatient + record.number_emergency + record.number_inpatient,
      n_meds_changed: meds.filter(m => m === "Up" || m === "Down").length,
      n_meds_taken: meds.filter(m => m !== "No").length,
      a1c_tested: +(record.A1Cresult !== "None"),
      glu_tested: +(record.max_glu_serum !== "None"),
      diag_1_grp: diagnosisGroup(record.diag_1),
      diag_2_grp: diagnosisGroup(record.diag_2),
      diag_3_grp: diagnosisGroup(record.diag_3),
    };
  }

  // The chance of readmission within 30 days, from 0 to 1.
  function predict(record) {
    const features = addFeatures(record), x = new Float64Array(M.size);
    for (const name in M.onehot) {
      const column = M.onehot[name][features[name]];
      if (column !== undefined) x[column] = 1;
    }
    for (const name in M.columns) x[M.columns[name]] = features[name];

    let total = 0;
    for (const tree of M.trees) {
      let node = tree[0];
      while (typeof node !== "number") node = tree[x[node[0]] <= node[1] ? node[2] : node[3]];
      total += node;
    }
    const { slope, intercept } = M.calibration;
    return 1 / (1 + Math.exp(-(slope * total + intercept)));
  }

  globalThis.predictReadmission = predict;
})();
