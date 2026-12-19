(ns audit.tree-audit-state
  "Pure CLJS helpers for auditing Three.js decision-tree splits, questions,
   routed test examples, and reviewer judgments. Zero DOM/React/Three imports."
  (:require [audit.datasets-state :as ds]
            [audit.state :as st]
            [clojure.string :as str]))

(def slice-options
  [[:boundary "Near Boundary"]
   [:errors "Errors (FP/FN)"]
   [:left "Left (<= tau)"]
   [:right "Right (> tau)"]])

(def example-verdict-options
  [[:correct "Correct"]
   [:incorrect "Incorrect"]
   [:ambiguous "Ambiguous"]])

(def node-verdict-options
  [[:correct "Split Correct"]
   [:incorrect "Split Incorrect"]
   [:needs-revision "Needs Revision"]])

(defn- fmt-fixed
  [v digits]
  (if (number? v) (.toFixed (double v) digits) "—"))

(defn schema-by-name
  "Indexes iteration :schema items by feature :name string."
  [iter-data]
  (into {}
        (keep (fn [item]
                (when-let [n (:name item)] [n item])))
        (:schema iter-data)))

(defn schema-for-node
  "Returns the schema question map for a split node, or nil for leaves."
  [iter-data node]
  (when-let [feat (and node (not (:is_leaf node)) (:feature node))]
    (get (schema-by-name iter-data) feat)))

(defn node-by-id-map
  "Indexes tree nodes from iter-data by :id."
  [iter-data]
  (into {} (map (juxt :id identity)) (get-in iter-data [:tree :nodes])))

(defn resolve-selected-node
  "Returns matching node from iter-data, else root split node or first node."
  [iter-data selected-node]
  (let [nodes (get-in iter-data [:tree :nodes])
        sid (if (map? selected-node) (:id selected-node) selected-node)]
    (or (when (some? sid) (some #(when (= (:id %) sid) %) nodes))
        (first (filter #(and (nil? (:parent_id %)) (not (:is_leaf %))) nodes))
        (first (filter #(not (:is_leaf %)) nodes))
        (first nodes))))

(defn- make-ancestor-step
  [smap cur child-id]
  (let [br (cond (nil? child-id) :target
                 (= child-id (:left_id cur)) :left
                 (= child-id (:right_id cur)) :right
                 :else :step)]
    {:node cur :branch br
     :schema (when-let [f (:feature cur)] (get smap f))}))

(defn ancestor-chain
  "Returns ordered root->node steps [{:node :schema :branch} ...] for node-id."
  [iter-data node-id]
  (let [by-id (node-by-id-map iter-data)
        smap (schema-by-name iter-data)]
    (loop [cur (get by-id node-id) child-id nil seen #{} acc []]
      (if (or (nil? cur) (contains? seen (:id cur)))
        (vec acc)
        (recur (get by-id (:parent_id cur)) (:id cur) (conj seen (:id cur))
               (cons (make-ancestor-step smap cur child-id) acc))))))

(defn- format-split-option
  [node]
  (let [lbl (or (:dimension node) (:feature node) "split")]
    [(:id node)
     (str "#" (:id node) " · " lbl " (<= " (fmt-fixed (:threshold node) 2) ")")]))

(defn- format-leaf-option
  [node]
  [(:id node)
   (str "Leaf #" (:id node) " · p=" (fmt-fixed (:p_anger node) 2)
        " (n=" (or (:n_samples node) 0) ")")])

(defn node-selector-options
  "Returns grouped options [{:group ... :options [...]}] for tree node select."
  [iter-data]
  (let [nodes (sort-by :id (get-in iter-data [:tree :nodes]))
        splits (filter #(not (:is_leaf %)) nodes)
        leaves (filter :is_leaf nodes)]
    (cond-> []
      (seq splits) (conj {:group (str "Split Nodes (" (count splits) ")")
                          :options (mapv format-split-option splits)})
      (seq leaves) (conj {:group (str "Leaf Nodes (" (count leaves) ")")
                          :options (mapv format-leaf-option leaves)}))))

(defn feature-score-for
  "Reads feature score from point :feature_scores (keyword or string key)."
  [pt feature-name]
  (when (and pt feature-name)
    (let [scores (or (:feature_scores pt) {})
          raw (or (get scores (keyword feature-name))
                  (get scores feature-name))]
      (when (number? raw) (double raw)))))

(defn point-branch-at-node
  "Determines :left, :right, or :leaf routing for a point at node."
  [node path-ids score]
  (if (or (nil? node) (:is_leaf node))
    :leaf
    (let [nid (:id node)
          idx (.indexOf (vec path-ids) nid)
          next-id (when (and (>= idx 0) (< (inc idx) (count path-ids)))
                    (nth path-ids (inc idx)))
          thr (:threshold node)]
      (cond
        (and (number? score) (number? thr))
        (if (<= (double score) (double thr)) :left :right)
        (= next-id (:left_id node)) :left
        (= next-id (:right_id node)) :right
        :else :leaf))))

(defn- enrich-point-for-node
  [r node pt]
  (let [paths (:tree_path_by_iter pt)
        path-ids (if (seq paths) (nth paths r []) [])]
    (when (some #(= % (:id node)) path-ids)
      (let [score (feature-score-for pt (:feature node))
            thr (:threshold node)
            margin (when (and (number? score) (number? thr))
                     (- (double score) (double thr)))
            status (st/point-status-at pt r)]
        {:point pt
         :test-idx (:test_idx pt)
         :split-score score
         :margin margin
         :abs-margin (if (number? margin) (js/Math.abs margin) 1e9)
         :branch (point-branch-at-node node path-ids score)
         :status status
         :error? (contains? #{:fp :fn} status)
         :y-true (int (or (:y_true pt) 0))}))))

(defn points-at-node
  "Returns audited test points whose tree path at iteration r visits node."
  [data iter-idx node]
  (when node
    (let [r (st/clamp-iter data iter-idx)]
      (into []
            (keep #(enrich-point-for-node r node %))
            (:audit_points data)))))

(defn- branch-stats
  [pts branch]
  (let [sub (filter #(= (:branch %) branch) pts)]
    {:count (count sub)
     :pos (count (filter #(= 1 (:y-true %)) sub))}))

(defn split-audit-summary
  "Builds complete audit context for selected node at iteration r."
  [data iter-idx iter-data node active-pt]
  (when node
    (let [by-id (node-by-id-map iter-data)
          pts (points-at-node data iter-idx node)
          ls (branch-stats pts :left) rs (branch-stats pts :right)
          aid (:id active-pt)
          ae (when (some? aid)
               (some #(when (= (:id (:point %)) aid) %) pts))]
      {:node node :schema (schema-for-node iter-data node)
       :left-node (get by-id (:left_id node))
       :right-node (get by-id (:right_id node))
       :points pts :n-reaching (count pts)
       :left-count (:count ls) :left-pos (:pos ls)
       :right-count (:count rs) :right-pos (:pos rs)
       :error-count (count (filter :error? pts))
       :active-entry ae :ancestors (ancestor-chain iter-data (:id node))})))

(defn filter-node-points
  "Filters and orders enriched node points by slice-key."
  [points slice-key]
  (let [pts (vec points)]
    (case slice-key
      :errors (vec (sort-by :abs-margin (filter :error? pts)))
      :left   (vec (sort-by #(if (number? (:split-score %))
                               (- (double (:split-score %)))
                               1e9)
                            (filter #(= (:branch %) :left) pts)))
      :right  (vec (sort-by #(if (number? (:split-score %))
                               (double (:split-score %))
                               1e9)
                            (filter #(= (:branch %) :right) pts)))
      (vec (sort-by :abs-margin pts)))))

(defn example-review-key
  "Canonical review map key for an audited example judgment at a split."
  [iter-idx node-id test-idx]
  [:example (int iter-idx) node-id test-idx])

(defn node-review-key
  "Canonical review map key for a split-level judgment."
  [iter-idx node-id]
  [:node (int iter-idx) node-id])

(defn set-review
  "Stores or updates a reviewer entry under rkey."
  [reviews rkey entry]
  (assoc (or reviews {}) rkey entry))

(defn clear-review
  "Removes a reviewer entry under rkey."
  [reviews rkey]
  (dissoc (or reviews {}) rkey))

(defn- bucket-verdict
  [acc verdict]
  (case verdict
    :correct   (update acc :correct inc)
    :incorrect (update acc :incorrect inc)
    (:ambiguous :needs-revision) (update acc :ambiguous inc)
    acc))

(defn review-summary
  "Aggregates review counts for iter-idx plus {node-id verdict} overlays."
  [reviews iter-idx]
  (let [r (int (or iter-idx 0))]
    (reduce-kv
     (fn [acc [kind it nid _] entry]
       (let [v (:verdict entry)]
         (if (or (nil? v) (not= (int it) r))
           acc
           (cond-> (bucket-verdict (update acc :total inc) v)
             (= kind :node) (assoc-in [:node-verdicts nid] v)))))
     {:total 0 :correct 0 :incorrect 0 :ambiguous 0 :node-verdicts {}}
     (or reviews {}))))

(defn- edn-val
  [v]
  (cond
    (nil? v) "nil"
    (keyword? v) (pr-str v)
    (number? v) (str v)
    (boolean? v) (str v)
    :else (str "\"" (ds/escape-edn-str v) "\"")))

(defn- format-review-entry
  [entry]
  (let [fields [[:review/kind (:kind entry)]
                [:review/iter (:iter entry)]
                [:review/node-id (:node-id entry)]
                [:review/test-idx (:test-idx entry)]
                [:review/feature (:feature entry)]
                [:review/question (:question entry)]
                [:review/score (:score entry)]
                [:review/threshold (:threshold entry)]
                [:review/branch (:branch entry)]
                [:review/y-true (:y-true entry)]
                [:review/verdict (:verdict entry)]
                [:review/note (or (:note entry) "")]
                [:review/updated-at (:updated-at entry)]]
        body (str/join "\n  "
                       (map (fn [[k v]] (str k " " (edn-val v))) fields))]
    (str " {" body "}")))

(defn format-reviews-edn
  "Serializes all recorded reviews into a readable, valid EDN vector."
  [reviews]
  (let [entries (->> (vals (or reviews {}))
                     (filter #(some? (:verdict %)))
                     (sort-by (juxt #(or (:iter %) 0)
                                    #(or (:node-id %) 0)
                                    #(if (= (:kind %) :node) -1
                                         (or (:test-idx %) 0)))))]
    (if (empty? entries)
      "[]"
      (str "[\n" (str/join "\n" (map format-review-entry entries)) "\n]"))))
