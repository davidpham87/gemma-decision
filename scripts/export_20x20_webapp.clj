#!/usr/bin/env bb
;; Export 10-dataset 20x20 Evidential + Vibe APO bundles and benchmark manifest
;; into webapp/public/data/apo_20x20/ for the CLJS Diagnostic Studio.

(ns export-20x20-webapp
  (:require [babashka.fs :as fs]
            [cheshire.core :as json]
            [clojure.string :as str]))

(def src-20x20 "results/apo_all10_vibe_20x20")
(def src-1x20 "results/apo_all10_vibe")
(def out-dir "webapp/public/data/apo_20x20")

(defn- read-json [path]
  (when (fs/exists? path)
    (json/parse-string (slurp (str path)) true)))

(defn- round4 [x]
  (when (number? x)
    (/ (Math/round (* (double x) 10000.0)) 10000.0)))

(defn- stage-metrics [bundle stage-kw]
  (let [m (get-in bundle [:xgb_benchmarks stage-kw :test])]
    {:auc (round4 (:roc_auc m))
     :f1 (round4 (:f1 m))
     :pr_auc (round4 (:pr_auc m))
     :n_features (get-in bundle [:xgb_benchmarks stage-kw :n_features])}))

(defn- apo-metrics [bundle]
  (let [t (get-in (last (:iterations bundle)) [:metrics :test])]
    {:auc (round4 (:roc_auc t))
     :f1 (round4 (:f1 t))
     :pr_auc (round4 (:pr_auc t))
     :log_loss (round4 (:log_loss t))}))

(defn- entry-summary [b20 b1]
  (let [m (:meta b20)
        vc (:vibe_cache_summary m)
        obs (:obs_verification m)]
    {:apo (apo-metrics b20)
     :xgb_embeddings (stage-metrics b20 :xgb_embeddings)
     :xgb_questions (stage-metrics b20 :xgb_questions)
     :xgb_prompt_only (stage-metrics b20 :xgb_prompt_only)
     :apo_1x20 (when b1 (apo-metrics b1))
     :xgb_q_1x20 (when b1 (stage-metrics b1 :xgb_questions))
     :n_accepted (:n_accepted_iters m)
     :n_trees (count (:residual_trees b20))
     :n_judgments (count (get-in b20 [:final_policy :judgments]))
     :vibe_reviews (or (:live_vibe_calls vc) (:vibe_reviews_completed m) 0)
     :kv_hit_pct (:provider_cache_hit_pct vc)
     :cost_usd (:total_cost_usd vc)
     :obs_verified (:reviewed_obs_hash_verified obs)
     :obs_total (:reviewed_obs_total obs)}))

(defn- build-entry [path b20 b1]
  (let [m (:meta b20)
        ds (:dataset_id m)]
    {:id ds :dataset_id ds :title (or (:title m) ds)
     :domain (or (:domain m) "")
     :n_iters (or (:n_iters m) 20)
     :url (str "data/apo_20x20/" (fs/file-name path))
     :summary (entry-summary b20 b1)}))

(defn- mean-pair [entries ks]
  (let [aucs (keep #(get-in % (conj ks :auc)) entries)
        f1s (keep #(get-in % (conj ks :f1)) entries)]
    {:auc (when (seq aucs) (round4 (/ (reduce + aucs) (count aucs))))
     :f1 (when (seq f1s) (round4 (/ (reduce + f1s) (count f1s))))}))

(defn- build-totals [entries]
  (let [sum-by (fn [k] (reduce + 0 (keep #(get-in % [:summary k]) entries)))
        kvs (keep #(get-in % [:summary :kv_hit_pct]) entries)]
    {:n_datasets (count entries)
     :total_rounds (reduce + 0 (map :n_iters entries))
     :total_reviews (sum-by :vibe_reviews)
     :total_obs_verified (sum-by :obs_verified)
     :total_obs_total (sum-by :obs_total)
     :mean_kv_hit_pct (when (seq kvs) (round4 (/ (reduce + kvs) (count kvs))))
     :total_cost_usd (round4 (sum-by :cost_usd))
     :apo (mean-pair entries [:summary :apo])
     :xgb_embeddings (mean-pair entries [:summary :xgb_embeddings])
     :xgb_questions (mean-pair entries [:summary :xgb_questions])
     :xgb_prompt_only (mean-pair entries [:summary :xgb_prompt_only])
     :apo_1x20 (mean-pair entries [:summary :apo_1x20])
     :xgb_q_1x20 (mean-pair entries [:summary :xgb_q_1x20])}))

(defn -main []
  (fs/create-dirs out-dir)
  (let [files (->> (fs/glob src-20x20 "*_audit_bundle.json")
                   (sort-by #(str (fs/file-name %))))
        entries (mapv (fn [p]
                        (let [fname (str (fs/file-name p))
                              b20 (read-json p)
                              b1 (read-json (fs/path src-1x20 fname))]
                          (spit (str (fs/path out-dir fname))
                                (json/generate-string b20))
                          (build-entry p b20 b1)))
                      files)
        manifest {:title "10-Dataset 20x20 Evidential + Vibe APO Benchmark"
                  :generated_from src-20x20
                  :totals (build-totals entries)
                  :models entries}]
    (spit (str (fs/path out-dir "manifest.json"))
          (json/generate-string manifest {:pretty true}))
    (println (str "[OK] Exported " (count entries) " bundles -> "
                  out-dir "/manifest.json"))))

(-main)
