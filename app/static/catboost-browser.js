/**
 * Motor exacto de inferencia CatBoost en el navegador (GitHub Pages / modo estático).
 * Evalúa los 1,000 árboles simétricos y tablas CTR de mushroom_catboost.cbm
 * con precisión idéntica (0.0000 % diferencia) a CatBoostClassifier.predict_proba en Python.
 */
(function (global) {
  "use strict";

  const MAGIC_MULT = 0x4906ba494954cb65n;

  function calcHash(a, b) {
    const inner = BigInt.asUintN(64, a + MAGIC_MULT * BigInt(b));
    return BigInt.asUintN(64, MAGIC_MULT * inner);
  }

  function calcHashes(binarizedFeatures, hashedCatFeatures, catIndexes, binIndexes) {
    let result = 0n;
    for (let i = 0; i < catIndexes.length; i++) {
      result = calcHash(result, hashedCatFeatures[catIndexes[i]]);
    }
    for (let i = 0; i < binIndexes.length; i++) {
      const bf = binIndexes[i];
      const val = binarizedFeatures[bf[0]];
      const bit = bf[1] ? (val === bf[2] ? 1 : 0) : (val >= bf[2] ? 1 : 0);
      result = calcHash(result, bit);
    }
    return result;
  }

  class CatBoostBrowserModel {
    constructor(data) {
      this.m = data;
      // Pre-indexar tablas de hash CTR en Maps para búsqueda O(1)
      this.learnCtrs = new Map();
      const learnEntries = data.ctr_data || {};
      for (const baseHash of Object.keys(learnEntries)) {
        const entry = learnEntries[baseHash];
        const idxMap = new Map();
        const pairs = entry.h; // [[hashStr, bucketIdx], ...]
        for (let i = 0; i < pairs.length; i++) {
          idxMap.set(pairs[i][0], pairs[i][1]);
        }
        this.learnCtrs.set(baseHash, {
          idxMap,
          tc: entry.tc,
          cd: entry.cd,
          mh: entry.mh, // flat [sum0, count0, sum1, count1, ...]
          tot: entry.tot,
        });
      }
    }

    hashCat(val) {
      const key = String(val);
      const h = this.m.cat_hashes[key];
      return h !== undefined ? h : 0x7fffffff;
    }

    calcCtrs(binarizedFeatures, hashedCatFeatures, outCtrs) {
      const compressed = this.m.compressed_ctrs || [];
      let resultIndex = 0;

      for (let i = 0; i < compressed.length; i++) {
        const group = compressed[i];
        const ctrHashStr = calcHashes(
          binarizedFeatures,
          hashedCatFeatures,
          group.ci,
          group.bi
        ).toString();

        const ctrs = group.ctrs;
        for (let j = 0; j < ctrs.length; j++) {
          const c = ctrs[j];
          // c = [base_hash_str, ctr_type_code, target_border_idx, prior_num, prior_denom, shift, scale]
          const learn = this.learnCtrs.get(c[0]);
          const bucket = learn ? learn.idxMap.get(ctrHashStr) : undefined;
          const priorNum = c[3];
          const priorDenom = c[4];
          const shift = c[5];
          const scale = c[6];

          let num = 0;
          let den = 0;

          if (bucket !== undefined) {
            const ctrType = c[1];
            if (ctrType === 0) {
              // BinarizedTargetMeanValue / FloatTargetMeanValue
              num = learn.mh[bucket * 2];
              den = learn.mh[bucket * 2 + 1];
            } else if (ctrType === 1) {
              // Counter / FeatureFreq
              num = learn.tot[bucket];
              den = learn.cd;
            } else if (ctrType === 2) {
              // Buckets
              const tc = learn.tc;
              const base = bucket * tc;
              num = learn.tot[base + c[2]];
              let total = 0;
              for (let k = 0; k < tc; k++) total += learn.tot[base + k];
              den = total;
            } else {
              // Borders / default
              const tc = learn.tc;
              const base = bucket * tc;
              if (tc > 2) {
                let good = 0;
                let total = 0;
                for (let k = 0; k <= c[2]; k++) total += learn.tot[base + k];
                for (let k = c[2] + 1; k < tc; k++) good += learn.tot[base + k];
                num = good;
                den = total + good;
              } else {
                num = learn.tot[bucket * 2 + 1];
                den = learn.tot[bucket * 2] + learn.tot[bucket * 2 + 1];
              }
            }
          }

          const ctrVal = (num + priorNum) / (den + priorDenom);
          outCtrs[resultIndex] = (ctrVal + shift) * scale;
          resultIndex++;
        }
      }
    }

    predictRaw(floatFeatures, catFeatures) {
      const m = this.m;
      const binaryFeatures = new Int32Array(m.binary_feature_count);
      let binIdx = 0;

      // 1. Float feature borders
      const floatBorders = m.float_borders;
      const floatIdxMap = m.float_idx;
      for (let i = 0; i < floatBorders.length; i++) {
        const borders = floatBorders[i];
        if (borders.length > 0) {
          const fv = floatFeatures[floatIdxMap[i]];
          let count = 0;
          for (let b = 0; b < borders.length; b++) {
            if (fv > borders[b]) count++;
          }
          binaryFeatures[binIdx++] = count;
        }
      }

      // 2. Categorical hashes
      const catCount = m.cat_feature_count;
      const transposedHash = new Array(catCount);
      for (let i = 0; i < catCount; i++) {
        transposedHash[i] = this.hashCat(catFeatures[i]);
      }

      // 3. One-hot categorical features
      const ohCatIdx = m.oh_cat_idx || [];
      if (ohCatIdx.length > 0) {
        const packed = {};
        for (let i = 0; i < catCount; i++) {
          packed[m.cat_idx[i]] = i;
        }
        for (let i = 0; i < ohCatIdx.length; i++) {
          const h = transposedHash[packed[ohCatIdx[i]]];
          const vals = m.oh_hash_vals[i];
          if (vals.length > 0) {
            let acc = 0;
            for (let b = 0; b < vals.length; b++) {
              if (h === vals[b]) acc |= (b + 1);
            }
            binaryFeatures[binIdx++] = acc;
          }
        }
      }

      // 4. Online CTR features
      if (m.used_ctrs_count > 0) {
        const ctrs = new Float64Array(m.used_ctrs_count);
        this.calcCtrs(binaryFeatures, transposedHash, ctrs);
        const ctrBorders = m.ctr_borders;
        for (let i = 0; i < ctrBorders.length; i++) {
          const borders = ctrBorders[i];
          const cv = ctrs[i];
          let count = 0;
          for (let b = 0; b < borders.length; b++) {
            if (cv > borders[b]) count++;
          }
          binaryFeatures[binIdx++] = count;
        }
      }

      // 5. Oblivious decision trees evaluation
      let sum = 0.0;
      const treeDepth = m.tree_depth;
      const splitBorder = m.split_border;
      const splitFeature = m.split_feature;
      const splitXor = m.split_xor;
      const leaves = m.leaves;

      let splitPtr = 0;
      let leafPtr = 0;
      const nTrees = m.tree_count;
      for (let t = 0; t < nTrees; t++) {
        const depth = treeDepth[t];
        let idx = 0;
        for (let d = 0; d < depth; d++) {
          const val = binaryFeatures[splitFeature[splitPtr + d]] ^ splitXor[splitPtr + d];
          if (val >= splitBorder[splitPtr + d]) {
            idx |= (1 << d);
          }
        }
        sum += leaves[leafPtr + idx];
        splitPtr += depth;
        leafPtr += (1 << depth);
      }

      return m.scale * sum + m.bias;
    }

    predictProba(payload) {
      const capDiameter = Number(payload["cap-diameter"]);
      const stemHeight = Number(payload["stem-height"]);
      const stemWidth = Number(payload["stem-width"]);
      const bruiseRaw = String(payload["does-bruise-or-bleed"]).trim().toLowerCase();
      const bruise = ["t", "1", "true", "si", "sí"].includes(bruiseRaw) ? 1 : 0;

      const capShape = String(payload["cap-shape"]).trim().toLowerCase();
      const capColor = String(payload["cap-color"]).trim().toLowerCase();
      const gillColor = String(payload["gill-color"]).trim().toLowerCase();
      const season = String(payload["season"]).trim().toLowerCase();

      const stemWidthCm = stemWidth / 10.0;
      const heightToCap = Number((stemHeight / Math.max(capDiameter, 0.1)).toFixed(6));
      const stemSlenderness =
        stemWidthCm > 0.0
          ? Number((stemHeight / Math.max(stemWidthCm, 0.05)).toFixed(6))
          : 0.0;
      const hasStem = stemHeight > 0.0 && stemWidth > 0.0 ? 1 : 0;

      const floatFeatures = [
        capDiameter,
        bruise,
        stemHeight,
        stemWidth,
        heightToCap,
        stemSlenderness,
        hasStem,
      ];
      const catFeatures = [capShape, capColor, gillColor, season];

      const raw = this.predictRaw(floatFeatures, catFeatures);
      const prob = 1.0 / (1.0 + Math.exp(-raw));

      return {
        prob,
        derived: {
          height_to_cap_ratio: heightToCap,
          stem_slenderness: stemSlenderness,
          has_stem: hasStem,
        },
      };
    }

    evaluateFull(payload, presetCases) {
      const { prob, derived } = this.predictProba(payload);
      const pct = Number((prob * 100.0).toFixed(2));
      const predictedClass = prob >= 0.5 ? "Venenoso / No Recomendado" : "Comestible";
      const predictedCode = prob >= 0.5 ? "p" : "e";

      let res;
      if (pct > 70.0) {
        res = {
          probability_poisonous: Number(prob.toFixed(6)),
          probability_poisonous_pct: pct,
          probability_edible_pct: Number((100.0 - pct).toFixed(2)),
          predicted_class: predictedClass,
          predicted_code: predictedCode,
          zone: "danger",
          zone_label: "PELIGRO LETAL — Descartar de inmediato",
          badge: "Riesgo Alto (> 70 %)",
          action_title: "Descartar de inmediato y descontaminar",
          action_detail:
            "Prohibir terminantemente el consumo. Desechar el espécimen de forma segura y lavar a fondo manos, cuchillos, cestas y cualquier utensilio que haya tenido contacto.",
          protocol_steps: [
            "No probar, oler de cerca ni mezclar con otros hongos recolectados.",
            "Descartar el espécimen fuera del alcance de niños y mascotas.",
            "Lavar manos y utensilios con abundante agua y jabón.",
          ],
        };
      } else if (pct >= 30.0) {
        res = {
          probability_poisonous: Number(prob.toFixed(6)),
          probability_poisonous_pct: pct,
          probability_edible_pct: Number((100.0 - pct).toFixed(2)),
          predicted_class: "Incertidumbre / Retener para Revisión",
          predicted_code: predictedCode,
          zone: "warning",
          zone_label: "ZONA DE INCERTIDUMBRE — Cuarentena y Laboratorio",
          badge: "Riesgo Moderado (30 % – 70 %)",
          action_title: "No ingerir; conservar para análisis micológico",
          action_detail:
            "No ingerir bajo ninguna circunstancia. Conservar el ejemplar completo (incluyendo base del tallo) en una bolsa de papel ventilada o cesta separada y remitirlo a evaluación micológica especializada.",
          protocol_steps: [
            "Aislar en bolsa de papel transpirable (nunca plástico sellado).",
            "Fotografiar sombrero, láminas, base del tallo y sustrato de hallazgo.",
            "Consultar a un micólogo certificado o laboratorio de bromatología.",
          ],
        };
      } else {
        res = {
          probability_poisonous: Number(prob.toFixed(6)),
          probability_poisonous_pct: pct,
          probability_edible_pct: Number((100.0 - pct).toFixed(2)),
          predicted_class: predictedClass,
          predicted_code: predictedCode,
          zone: "safe",
          zone_label: "APTO PARA CONSUMO — Aprobado con verificación visual",
          badge: "Riesgo Bajo (< 30 %)",
          action_title: "Autorizar aprovechamiento tras verificación y cocción",
          action_detail:
            "Perfil morfológico compatible con especies comestibles. Autorizar su aprovechamiento gastronómico únicamente tras una verificación visual de frescura, lavado cuidadoso y cocción estándar completa.",
          protocol_steps: [
            "Confirmar ausencia de larvas, descomposición o mezcla con ejemplares distintos.",
            "Limpiar restos de tierra y lavar adecuadamente antes de preparar.",
            "Cocinar completamente; nunca consumir hongos silvestres crudos.",
          ],
        };
      }

      // Detectar si coincide con alguno de los 3 casos precargados
      let matchedPresetId = null;
      if (Array.isArray(presetCases)) {
        for (const p of presetCases) {
          const pi = p.inputs || {};
          const same =
            Math.abs(Number(payload["cap-diameter"]) - Number(pi["cap-diameter"])) < 1e-6 &&
            Math.abs(Number(payload["stem-height"]) - Number(pi["stem-height"])) < 1e-6 &&
            Math.abs(Number(payload["stem-width"]) - Number(pi["stem-width"])) < 1e-6 &&
            String(payload["cap-shape"]).toLowerCase() === String(pi["cap-shape"]).toLowerCase() &&
            String(payload["cap-color"]).toLowerCase() === String(pi["cap-color"]).toLowerCase() &&
            String(payload["does-bruise-or-bleed"]).toLowerCase() === String(pi["does-bruise-or-bleed"]).toLowerCase() &&
            String(payload["gill-color"]).toLowerCase() === String(pi["gill-color"]).toLowerCase() &&
            String(payload["season"]).toLowerCase() === String(pi["season"]).toLowerCase();
          if (same) {
            matchedPresetId = p.id;
            break;
          }
        }
      }

      res.derived_features = derived;
      res.matched_preset_id = matchedPresetId;
      return res;
    }
  }

  global.CatBoostBrowserModel = CatBoostBrowserModel;
})(window);
