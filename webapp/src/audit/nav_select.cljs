(ns audit.nav-select
  "Reusable adaptive choice control: buttons when <= 5 choices,
   accessible labeled <select> when > 5 choices (or :always-select? true)."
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
    :options [[:catalog "Datasets & Embeddings (65)"]
              [:examples "Dataset Examples (65)"]]}])

(defn- format-nav-option
  [{:keys [eval-count catalog-count]} [k lbl]]
  (let [cnt (case k :datasets eval-count (:catalog :examples) catalog-count nil)
        base (str/replace lbl #"\s*\(\d+\)$" "")]
    [k (if cnt (str base " (" cnt ")") lbl)]))

(defn nav-groups-with-counts
  "Returns primary-nav-groups with optional dynamic eval/catalog counts."
  [counts]
  (mapv (fn [grp]
          (update grp :options
                  (fn [opts] (mapv #(format-nav-option counts %) opts))))
        primary-nav-groups))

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
  "Returns true when option count exceeds threshold or always-select? is true."
  ([options]
   (use-select? options false))
  ([options always-select?]
   (boolean (or always-select?
                (> (count (flatten-options options)) select-threshold)))))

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

(defn resolve-unlisted-label
  "Resolves disabled fallback option label for an unlisted value."
  [unlisted-label value]
  (cond
    (fn? unlisted-label) (unlisted-label value)
    (string? unlisted-label) unlisted-label
    (some? value) (str "Unlisted ("
                       (if (keyword? value) (name value) value) ")")
    :else "Select..."))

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

(defn- select-attrs
  [{:keys [id aria-label label sel-cls missing? enc hint-id lut on-change]}]
  {:id id
   :class sel-cls
   :aria-label (or aria-label label)
   :aria-describedby hint-id
   :value (if missing? "__unlisted__" enc)
   :on-change #(let [raw (.. % -target -value)]
                 (when (contains? lut raw)
                   (on-change (get lut raw))))})

(defn- select-choice-view
  [{:keys [id label options value on-change select-cls aria-label
           unlisted-label hint]}]
  (let [lut (value-lookup options)
        enc (encode-value value)
        missing? (not (contains? lut enc))
        lbl-id (when (and id label) (str id "-label"))
        hint-id (when (and id hint) (str id "-hint"))
        sel-cls (str "filter-select" (when select-cls (str " " select-cls)))]
    [:div.choice-field
     (when label [:label.choice-label {:id lbl-id :for id} label])
     [:select (select-attrs {:id id :aria-label aria-label :label label
                             :sel-cls sel-cls :missing? missing? :enc enc
                             :hint-id hint-id :lut lut :on-change on-change})
      (when missing?
        [:option {:value "__unlisted__" :disabled true}
         (resolve-unlisted-label unlisted-label value)])
      (render-select-body options)]
     (when hint
       [:span.choice-hint {:id hint-id} hint])]))

(defn- button-choice-view
  [{:keys [id label options value on-change aria-label hint]}]
  (let [hint-id (when (and id hint) (str id "-hint"))]
    [:div.choice-field
     [:div.header-meta {:role "group"
                        :aria-label (or aria-label label)
                        :aria-describedby hint-id}
      (when label [:span.choice-label label])
      (for [[v lbl] (flatten-options options)
            :let [act? (= v value)]]
        ^{:key (encode-value v)}
        [:button.btn {:type "button"
                      :class (when act? "btn-active")
                      :aria-pressed act?
                      :on-click #(on-change v)}
         lbl])]
     (when hint
       [:span.choice-hint {:id hint-id} hint])]))

(defn adaptive-choice
  "Renders buttons when <= 5 options, or <select> when > 5 or :always-select?."
  [props]
  (if (use-select? (:options props) (:always-select? props))
    [select-choice-view props]
    [button-choice-view props]))

(defn- primary-nav-buttons
  [opts active-tab on-select-tab]
  [:div.header-meta
   (for [[tab lbl] (flatten-options opts)
         :let [act? (= tab active-tab)]]
     ^{:key tab}
     [:button.btn {:type "button"
                   :class (when act? "btn-active")
                   :aria-current (when act? "page")
                   :on-click #(on-select-tab tab)}
      lbl])])

(defn primary-nav
  "Primary app navigation landmark switching to <select> when > 5 views."
  [{:keys [active-tab on-select-tab eval-count catalog-count]}]
  (let [opts (if (or eval-count catalog-count)
               (nav-groups-with-counts {:eval-count eval-count
                                        :catalog-count catalog-count})
               primary-nav-groups)]
    [:nav.primary-nav {:aria-label "Primary"}
     (if (use-select? opts)
       [select-choice-view {:id "primary-view-select" :label "View"
                            :aria-label "Select primary workspace view"
                            :select-cls "nav-select" :options opts
                            :value active-tab :on-change on-select-tab}]
       [primary-nav-buttons opts active-tab on-select-tab])]))

(defn format-choice-summary
  "Returns concise count hint like \"6 views\" or \"66 datasets\"."
  [options noun]
  (let [n (count (flatten-options options))]
    (str n " " (str/trim noun) (when (not= n 1) "s"))))
