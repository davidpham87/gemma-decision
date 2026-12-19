(ns audit.nav-select
  "Reusable adaptive choice control: buttons when <= 5 choices,
   accessible labeled <select> when > 5 choices."
  (:require [clojure.string :as str]))

(def select-threshold 5)

(def primary-nav-groups
  [{:group "Evaluators & Benchmarks"
    :options [[:datasets "Dataset Evaluator (6)"]]}
   {:group "GoEmotions Anger Auditors"
    :options [[:audit "WebGL Audit"]
              [:policy "Policy & 50-Iter Replay"]
              [:ga "GA & Node Diagnostics"]]}
   {:group "Multimodal Catalog"
    :options [[:catalog "Datasets & Embeddings"]
              [:examples "Dataset Examples"]]}])

(defn grouped?
  "Returns true when options use [{:group ... :options [...]}] shape."
  [options]
  (let [first-opt (first options)]
    (and (map? first-opt) (contains? first-opt :options))))

(defn flatten-options
  "Flattens flat or grouped option specs into [[value label] ...]."
  [options]
  (if (grouped? options)
    (vec (mapcat :options options))
    (vec options)))

(defn use-select?
  "Returns true when option count exceeds select-threshold (5)."
  [options]
  (> (count (flatten-options options)) select-threshold))

(defn encode-value
  "Encodes option values (nil, keyword, int, string) as HTML option strings."
  [v]
  (cond
    (nil? v) "__nil__"
    (keyword? v) (str "kw:" (subs (str v) 1))
    (number? v) (str "num:" v)
    :else (str "str:" v)))

(defn value-lookup
  "Builds {encoded-string original-value} map for lossless select round-trips."
  [options]
  (into {}
        (map (fn [[v _]] [(encode-value v) v]))
        (flatten-options options)))

(defn- render-option
  [[v lbl]]
  ^{:key (encode-value v)}
  [:option {:value (encode-value v)} lbl])

(defn- render-select-body
  [options]
  (if (grouped? options)
    (for [{:keys [group options]} options]
      ^{:key group}
      [:optgroup {:label group}
       (map render-option options)])
    (map render-option options)))

(defn- select-choice-view
  [{:keys [id label options value on-change select-cls aria-label]}]
  (let [lut (value-lookup options)
        enc (encode-value value)
        missing? (not (contains? lut enc))
        lbl-id (when (and id label) (str id "-label"))
        sel-cls (str "filter-select" (when select-cls (str " " select-cls)))]
    [:div.choice-field
     (when label
       [:label.choice-label {:id lbl-id :for id} label])
     [:select {:id id
               :class sel-cls
               :aria-label (or aria-label label)
               :value (if missing? "__unlisted__" enc)
               :on-change #(let [raw (.. % -target -value)]
                             (when (contains? lut raw)
                               (on-change (get lut raw))))}
      (when missing?
        [:option {:value "__unlisted__" :disabled true} "Jump..."])
      (render-select-body options)]]))

(defn- button-choice-view
  [{:keys [label options value on-change aria-label]}]
  [:div.header-meta {:role "group" :aria-label (or aria-label label)}
   (when label [:span.choice-label label])
   (for [[v lbl] (flatten-options options)
         :let [act? (= v value)]]
     ^{:key (encode-value v)}
     [:button.btn {:type "button"
                   :class (when act? "btn-active")
                   :aria-pressed act?
                   :on-click #(on-change v)}
      lbl])])

(defn adaptive-choice
  "Renders inline buttons when <= 5 options, or a labeled <select> when > 5."
  [props]
  (if (use-select? (:options props))
    [select-choice-view props]
    [button-choice-view props]))

(defn primary-nav
  "Primary app navigation landmark switching to <select> when > 5 views."
  [{:keys [active-tab on-select-tab]}]
  (let [opts primary-nav-groups
        nav-props {:id "primary-view-select"
                   :label "View"
                   :aria-label "Select primary workspace view"
                   :select-cls "nav-select"
                   :options opts
                   :value active-tab
                   :on-change on-select-tab}]
    [:nav.primary-nav {:aria-label "Primary"}
     (if (use-select? opts)
       [select-choice-view nav-props]
       [:div.header-meta
        (for [[tab lbl] (flatten-options opts)
              :let [act? (= tab active-tab)]]
          ^{:key tab}
          [:button.btn {:type "button"
                        :class (when act? "btn-active")
                        :aria-current (when act? "page")
                        :on-click #(on-select-tab tab)}
           lbl])])]))

(defn format-choice-summary
  "Returns concise count hint like \"6 views\" or \"66 datasets\"."
  [options noun]
  (let [n (count (flatten-options options))]
    (str n " " (str/trim noun) (when (not= n 1) "s"))))
