(ns audit.policy-replay
  "Pure CLJS policy diff/patch replay engine, rubric hierarchy extractor, and
   orthogonal regime comparison helpers. Zero React, Three.js, or DOM imports.")

(defn- apply-field-patch
  [target fchanges]
  (reduce-kv
   (fn [acc k {:keys [after]}]
     (if (nil? after)
       (dissoc acc k)
       (assoc acc k after)))
   (or target {})
   (or fchanges {})))

(defn apply-policy-diff
  "Purely applies a structural policy diff map to reconstruct the next version."
  [base-policy diff]
  (if-not diff
    base-policy
    (let [jdiff (:judgments diff)
          j0 (or (:judgments base-policy) {})
          j1 (apply dissoc j0 (map keyword (:removed jdiff)))
          j2 (merge j1 (:added jdiff))
          j3 (reduce-kv (fn [acc k ch]
                          (assoc acc k (apply-field-patch (get acc k) ch)))
                        j2 (or (:modified jdiff) {}))
          d1 (apply-field-patch (:decisions base-policy) (:decisions diff))]
      (assoc base-policy
             :parent_version (:from_version diff)
             :version (:to_version diff)
             :judgments j3
             :decisions d1))))

(defn clamp-replay-iter
  "Clamps replay iteration index into [0, count(iterations)-1]."
  [bundle idx]
  (let [n (count (:iterations bundle))]
    (if (pos? n) (max 0 (min (int (or idx 0)) (dec n))) 0)))

(defn reconstruct-policy-at
  "Reconstructs exact policy version k purely from :v0_policy + diffs 1..k."
  [bundle k]
  (let [target (clamp-replay-iter bundle k)
        iters (:iterations bundle)]
    (reduce (fn [pol rec] (apply-policy-diff pol (:diff rec)))
            (:v0_policy bundle)
            (subvec (vec iters) 1 (inc target)))))

(defn judgment-entries
  "Returns sorted judgment maps with :id, separated into rubrics and leaves."
  [policy]
  (let [entries (sort-by :id
                         (map (fn [[k v]] (assoc v :id (name k)))
                              (:judgments policy)))]
    {:rubrics (vec (filter #(= (:kind %) "rubric") entries))
     :leaves (vec (filter #(not= (:kind %) "rubric") entries))}))

(defn summarize-diff
  "Extracts compact added/modified/removed summary from a policy diff map."
  [diff]
  (let [jd (:judgments diff)]
    {:added (vec (sort (map name (keys (:added jd)))))
     :removed (vec (sort (map name (:removed jd))))
     :modified (vec (for [[k ch] (sort-by (comp name key) (:modified jd))]
                      {:id (name k)
                       :fields (vec (for [[fk {:keys [before after]}] ch]
                                      {:field (name fk) :before before :after after}))}))
     :decision-fields (vec (sort (map name (keys (:decisions diff)))))}))

(defn- regime-row
  [k r]
  {:key k :mode (:mode r) :accepted (:n_accepted r)
   :n-judgments (:final_n_judgments r)
   :train-ll (get-in r [:final_train :log_loss])
   :val-ll (get-in r [:final_val :log_loss])
   :test-ll (get-in r [:final_test :log_loss])
   :train-roc (get-in r [:final_train :roc_auc])
   :test-roc (get-in r [:final_test :roc_auc])
   :best-test-roc (get-in r [:best_test_roc :roc_auc])
   :best-test-iter (get-in r [:best_test_roc :iter])
   :test-f1 (get-in r [:final_test :f1])
   :min-pres (:min_test_preserved_rate r)
   :regressions (:total_test_regressions r)
   :gains (:total_test_gains r)
   :mean-orth (:mean_accepted_sample_orth r)
   :hit-rate (:soa_cache_hit_rate r)
   :iterations (:iterations r)})

(defn regime-summary-rows
  "Normalizes orthogonal overfit vs val-gated comparison JSON into table rows."
  [orth-data]
  (let [order [:train_overfit_orth_stable :val_gated_orth_stable
               :train_overfit_unconstrained]]
    (vec (for [k order :let [r (get orth-data k)] :when r]
           (regime-row k r)))))

(defn snapshot-iterations
  "Returns sorted iteration numbers present in :error_cluster_snapshots."
  [bundle]
  (vec (sort (keep :iteration (:error_cluster_snapshots bundle)))))

(defn snapshot-at-iter
  "Returns {:iteration k :split split-key :n_fp ... :n_fn ... :fp_clusters ... :fn_clusters ...}."
  [bundle snap-iter split-key]
  (let [snaps (:error_cluster_snapshots bundle)
        hit (or (some #(when (= (:iteration %) snap-iter) %) snaps)
                (last snaps))]
    (when hit
      (get hit (or split-key :test)))))

(defn topic-label
  "Formats a snake_case topic key like topic_politics_injustice into a clean title."
  [topic-id]
  (let [s (str (or topic-id "unassigned"))
        trimmed (if (.startsWith s "topic_") (.slice s 6) s)]
    (.replace trimmed (js/RegExp. "_" "g") " ")))
