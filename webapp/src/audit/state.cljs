(ns audit.state
  "Pure CLJS state & data query helpers for GoEmotions Anger APO auditing.
   Zero DOM, React, Three.js, or Cosmograph imports."
  (:require [clojure.string :as str]))

(defn clamp-iter
  "Clamps iteration index r to valid [0, max-idx] bounds."
  [data iter-idx]
  (let [n (count (:iterations data))]
    (if (zero? n)
      0
      (max 0 (min (dec n) (int (or iter-idx 0)))))))

(defn current-iteration
  "Returns the iteration map at index r (clamped)."
  [data iter-idx]
  (let [iters (:iterations data)]
    (when (seq iters)
      (nth iters (clamp-iter data iter-idx)))))

(defn point-status-at
  "Computes :tp, :tn, :fp, or :fn for an audit point at iteration r."
  [pt iter-idx]
  (let [y (int (or (:y_true pt) 0))
        preds (:preds_by_iter pt)
        r (max 0 (min (dec (count preds)) (int (or iter-idx 0))))
        pred (if (seq preds) (int (nth preds r 0)) 0)]
    (case [y pred]
      [1 1] :tp
      [0 0] :tn
      [0 1] :fp
      [1 0] :fn
      :tn)))

(defn flip-event
  "Returns flip keyword between prev-status and cur-status, or :steady."
  [prev-st cur-st]
  (if (= prev-st cur-st)
    :steady
    (case [prev-st cur-st]
      [:fp :tn] :fp->tn
      [:fn :tp] :fn->tp
      [:tp :fn] :tp->fn
      [:tn :fp] :tn->fp
      :steady)))

(defn point-flip-at
  "Computes flip event for point pt from iteration (r-1) to r."
  [pt iter-idx]
  (let [r (int (or iter-idx 0))]
    (if (<= r 0)
      :steady
      (flip-event (point-status-at pt (dec r))
                  (point-status-at pt r)))))

(defn select-point-by-id
  "Finds an audit point by :id, falling back to first point."
  [data point-id]
  (let [pts (:audit_points data)]
    (or (first (filter #(= (:id %) point-id) pts))
        (first pts))))

(defn find-point-id-by-test-idx
  "Maps a continuous_loss_examples :idx to its audit_points :id."
  [data test-idx]
  (:id (first (filter #(= (:test_idx %) test-idx) (:audit_points data)))))

(defn filter-continuous-loss
  "Filters continuous_loss_examples by kind (:all/:fp/:fn) and search text."
  [examples {:keys [kind-filter query]
             :or {kind-filter :all query ""}}]
  (let [q (str/lower-case (str/trim (or query "")))]
    (into []
          (filter (fn [ex]
                    (let [k-ok? (case kind-filter
                                  :fp (zero? (int (:y_true ex 0)))
                                  :fn (= 1 (int (:y_true ex 0)))
                                  true)
                          t-ok? (or (str/blank? q)
                                    (str/includes?
                                     (str/lower-case (str (:text ex))) q))]
                      (and k-ok? t-ok?))))
          examples)))

(defn feature-breakdown
  "Joins iteration schema items with point :feature_scores for display."
  [iter-data pt]
  (let [scores (or (:feature_scores pt) {})]
    (mapv (fn [item]
            (let [fname (:name item)
                  k (keyword fname)
                  raw (or (get scores k) (get scores fname) 0.0)]
              (assoc item :score (double raw))))
          (:schema iter-data))))

(defn- path-step-entry
  [by-id smap scores path-ids idx nid]
  (let [node (get by-id nid)
        next-id (get path-ids (inc idx))
        fname (:feature node)
        val (when fname (or (get scores (keyword fname)) (get scores fname)))
        q (when fname (get-in smap [fname :policy_question]))
        branch (cond (nil? next-id) :leaf
                     (= next-id (:left_id node)) :left
                     (= next-id (:right_id node)) :right
                     :else :step)]
    {:node node :score val :branch branch :policy_question q}))

(defn tree-path-trace
  "Joins point tree_path_by_iter[r] with tree nodes, schema questions, scores."
  [iter-data pt iter-idx]
  (let [paths (:tree_path_by_iter pt)
        r (max 0 (min (dec (count paths)) (int (or iter-idx 0))))
        path-ids (vec (nth paths r []))
        by-id (into {} (map (juxt :id identity)) (get-in iter-data [:tree :nodes]))
        smap (into {} (keep #(when-let [n (:name %)] [n %])) (:schema iter-data))
        scores (or (:feature_scores pt) {})]
    (mapv #(path-step-entry by-id smap scores path-ids %1 %2)
          (range (count path-ids))
          path-ids)))

(defn point-audit-summary
  "Builds complete per-input decision audit breakdown at iteration r."
  [data iter-idx point-id]
  (when-let [pt (select-point-by-id data point-id)]
    (let [r (clamp-iter data iter-idx)
          iter-data (current-iteration data r)
          probs (:probs_by_iter pt)
          losses (:losses_by_iter pt)]
      {:point pt
       :iter-idx r
       :status (point-status-at pt r)
       :flip (point-flip-at pt r)
       :prob (if (seq probs) (double (nth probs r 0.0)) 0.0)
       :loss (if (seq losses) (double (nth losses r 0.0)) 0.0)
       :features (feature-breakdown iter-data pt)
       :tree-trace (tree-path-trace iter-data pt r)})))

(defn check-state-invariants
  "Verifies state query consistency across iterations and audit points."
  [data iter-idx]
  (let [r (clamp-iter data iter-idx)
        pts (:audit_points data)
        statuses (map #(point-status-at % r) pts)]
    {:n-iterations (count (:iterations data))
     :clamped-iter r
     :n-audit-points (count pts)
     :valid-statuses? (every? #{:tp :tn :fp :fn} statuses)
     :closs-zero-flips? (every? #(zero? (int (:flip_count % 0)))
                                (:continuous_loss_examples data))}))
