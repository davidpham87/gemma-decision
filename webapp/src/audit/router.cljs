(ns audit.router
  "Pure route table, hash parsing/formatting, and browser hash sync helpers.
   Deep links: #catalog?ds=crisismmd, #examples?ds=QCRI/CrisisMMD."
  (:require [clojure.string :as str]))

(def default-tab :audit)

(def route-table
  {:datasets {:tab :datasets
              :slug "datasets"
              :group "Evaluators & Benchmarks"
              :nav-label "Dataset Evaluator (6)"
              :title "gemma-decision · 6-Dataset Evaluator"
              :doc-title "6-Dataset Evaluator · gemma-decision Auditor"}
   :audit    {:tab :audit
              :slug "audit"
              :group "GoEmotions Anger Auditors"
              :nav-label "WebGL Audit"
              :title "GoEmotions Anger · APO & Radial Tree Auditor"
              :doc-title "WebGL Audit · gemma-decision Auditor"}
   :policy   {:tab :policy
              :slug "policy"
              :group "GoEmotions Anger Auditors"
              :nav-label "Policy & 50-Iter Replay"
              :title "GoEmotions Anger · Policy & 50-Iter Replay"
              :doc-title "Policy Replay · gemma-decision Auditor"}
   :ga       {:tab :ga
              :slug "ga"
              :group "GoEmotions Anger Auditors"
              :nav-label "GA & Node Diagnostics"
              :title "GoEmotions Anger · GA & Node Diagnostics"
              :doc-title "GA Diagnostics · gemma-decision Auditor"}
   :catalog  {:tab :catalog
              :slug "catalog"
              :group "Multimodal Catalog"
              :nav-label "Datasets & Embeddings (65)"
              :title "Multimodal Catalog · Datasets & Embeddings"
              :doc-title "Datasets Catalog · gemma-decision Auditor"}
   :examples {:tab :examples
              :slug "examples"
              :group "Multimodal Catalog"
              :nav-label "Dataset Examples (65)"
              :title "Multimodal Catalog · Dataset Examples"
              :doc-title "Dataset Examples · gemma-decision Auditor"}
   :diag     {:tab :diag
              :slug "diag"
              :group "Evaluators & Benchmarks"
              :nav-label "Model Diagnostics"
              :title "gemma-decision · Decision Model Diagnostics"
              :doc-title "Model Diagnostics · gemma-decision Auditor"}})

(def route-order [:datasets :audit :policy :ga :catalog :examples :diag])

(def ^:private slug->tab
  (into {} (map (fn [[k m]] [(:slug m) k]) route-table)))

(defn route-meta
  "Returns route metadata map for tab, defaulting to :audit."
  [tab]
  (get route-table tab (get route-table default-tab)))

(defn route-title
  "Returns dynamic header H1 title for tab."
  [tab]
  (:title (route-meta tab)))

(defn- decode-param
  [raw]
  (try
    (js/decodeURIComponent raw)
    (catch :default _ raw)))

(defn- parse-query-ds
  [query-str]
  (when (seq query-str)
    (some (fn [pair]
            (let [[k v] (str/split pair #"=" 2)]
              (when (and (= k "ds") (seq v))
                (decode-param v))))
          (str/split query-str #"&"))))

(defn parse-hash
  "Parses a URL hash string into {:tab kw :ds string-or-nil}."
  [hash-str]
  (let [cleaned (-> (or hash-str "")
                    (str/replace #"^#+" "")
                    str/trim)
        [slug q] (str/split cleaned #"\?" 2)
        tab (get slug->tab (str/lower-case (or slug "")) default-tab)
        ds-id (when (contains? slug->tab (str/lower-case (or slug "")))
                (parse-query-ds q))]
    {:tab tab :ds (when (seq ds-id) ds-id)}))

(defn format-hash
  "Formats {:tab kw :ds optional-id} into a URL hash string."
  ([tab] (format-hash tab nil))
  ([tab ds-id]
   (let [slug (:slug (route-meta tab))]
     (if (and ds-id (seq (str ds-id)))
       (str "#" slug "?ds=" (js/encodeURIComponent (str ds-id)))
       (str "#" slug)))))

(defn route-subtitle
  "Builds contextual header subtitle for the active route."
  [tab {:keys [model-id mrl-dim audit-count source eval-count
               catalog-count examples-count]}]
  (case tab
    :datasets (str (or eval-count 6)
                   " trained benchmarks · calibration, curves & ablation")
    :catalog  (str "Multimodal Catalog · " (or catalog-count 0)
                   " datasets · runtime projections & embeddings")
    :examples (str "Multimodal Catalog · " (or catalog-count 0)
                   " datasets · " (or examples-count 0) " previews")
    :diag     "Decision Models · Original vs Final Policy, Trees, 2x2/LOO & Vibe FP/FN"
    (str (or model-id "model") " · " (or mrl-dim 256) "d · "
         (or audit-count 0) " audited test points · "
         (if (= source :json) "Live JSON" "Embedded Fixture"))))

(defn route-document-title
  "Returns browser document.title for tab and optional focused dataset id."
  [tab ds-id]
  (let [base (:doc-title (route-meta tab))]
    (if (and ds-id (seq (str ds-id)))
      (str ds-id " · " base)
      base)))

(defn route-announcement
  "Returns concise aria-live announcement text for route changes."
  [tab ds-id]
  (let [lbl (:nav-label (route-meta tab))]
    (if (and ds-id (seq (str ds-id)))
      (str "Viewing " lbl " — " ds-id)
      (str "Viewing " lbl))))

(defn parse-search-route
  "Parses URL query string (?panel=diag&ds=...) into {:tab kw :ds ...} or nil."
  [search-str]
  (let [cleaned (str/replace (or search-str "") #"^\?+" "")
        pairs (when (seq cleaned)
                (into {} (keep (fn [p]
                                 (let [[k v] (str/split p #"=" 2)]
                                   (when (and (seq k) (seq v))
                                     [k (decode-param v)])))
                               (str/split cleaned #"&"))))
        panel (some-> (get pairs "panel") str/lower-case)
        tab (get slug->tab panel)]
    (when tab
      {:tab tab :ds (get pairs "ds")})))

(defn read-current-route
  "Reads the active route from window.location.hash or ?panel= query param."
  []
  (if (exists? js/window)
    (let [h (.. js/window -location -hash)
          s (.. js/window -location -search)]
      (if (seq (str/replace (or h "") #"^#+" ""))
        (parse-hash h)
        (or (parse-search-route s) {:tab default-tab :ds nil})))
    {:tab default-tab :ds nil}))

(defn sync-document-title!
  "Updates document.title to match the current view and optional dataset."
  [tab ds-id]
  (when (exists? js/document)
    (set! (.-title js/document) (route-document-title tab ds-id))))

(defn sync-hash!
  "Writes formatted hash via pushState (explicit jump) or replaceState."
  [tab ds-id push?]
  (when (and (exists? js/window) (.-history js/window))
    (let [target (format-hash tab ds-id)
          cur (.. js/window -location -hash)]
      (when (not= cur target)
        (if push?
          (.pushState (.-history js/window) nil "" target)
          (.replaceState (.-history js/window) nil "" target))))))

(defn bind-hashchange!
  "Subscribes on-route to browser hashchange events; returns unbind fn."
  [on-route]
  (when (exists? js/window)
    (let [handler (fn [_] (on-route (read-current-route)))]
      (.addEventListener js/window "hashchange" handler)
      #(.removeEventListener js/window "hashchange" handler))))

(defn active-ds-for-tab
  "Returns the currently focused dataset id for tab from app-state."
  [s]
  (case (:active-tab s)
    :datasets (get-in s [:datasets-eval :active-id])
    :examples (:examples-dataset-id s)
    :catalog  (first (:expanded-dataset-ids s))
    :diag     (:diag-model-id s)
    nil))

(defn subtitle-ctx
  "Builds subtitle context map from app-state."
  [{:keys [data source datasets-eval datasets-catalog datasets-examples]}]
  (let [meta (:meta data)
        ex-map (:examples_by_dataset datasets-examples)]
    {:model-id (:model_id meta)
     :mrl-dim (:mrl_dim meta)
     :audit-count (count (:audit_points data))
     :source source
     :eval-count (some-> datasets-eval :manifest :datasets count)
     :catalog-count (some-> datasets-catalog :datasets count)
     :examples-count (when ex-map (reduce + 0 (map count (vals ex-map))))}))
