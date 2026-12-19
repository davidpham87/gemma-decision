(ns audit.datasets-state
  "Pure CLJS helpers for Datasets & Embeddings catalog and Examples explorer.
   Zero DOM, React, Three.js, or Cosmograph imports."
  (:require [clojure.string :as str]))

(def status-meta
  {"trained-embedded"     {:label "Trained & Embedded" :short "Trained"
                           :cls "status-pill-trained" :rank 0}
   "benchmarked-external" {:label "Benchmarked (Ext)" :short "Benchmarked"
                           :cls "status-pill-bench" :rank 1}
   "ready-image-text"     {:label "Ready (Img+Txt)" :short "Ready I+T"
                           :cls "status-pill-ready" :rank 2}
   "ready-image-only"     {:label "Ready (Image-Only)" :short "Image-Only"
                           :cls "status-pill-img" :rank 3}
   "needs-wrapper-audio"  {:label "Needs Wrapper (Audio)" :short "Audio Wrap"
                           :cls "status-pill-wrap" :rank 4}
   "needs-wrapper-video"  {:label "Needs Wrapper (Video)" :short "Video Wrap"
                           :cls "status-pill-wrap" :rank 5}
   "excluded-trap"        {:label "Excluded / Trap" :short "Excluded"
                           :cls "status-pill-excluded" :rank 6}})

(def status-filter-chips
  [["all" "All"]
   ["trained-embedded" "Trained"]
   ["benchmarked-external" "Benchmarked"]
   ["ready-image-text" "Ready I+T"]
   ["ready-image-only" "Image-Only"]
   ["needs-wrapper" "Needs Wrapper"]
   ["excluded-trap" "Excluded"]])

(def sort-options
  [[:status "Status"]
   [:rows "Rows (desc)"]
   [:t4 "T4 Time (asc)"]
   [:cpu "CPU Time (asc)"]
   [:name "Name (A-Z)"]
   [:embeddings "Embeddings (desc)"]])

(def source-meta
  {"local-repo"    {:label "local-repo" :cls "badge-tp"}
   "hf-api"        {:label "hf-api" :cls "badge-flip"}
   "hf-first-rows" {:label "hf-first-rows" :cls "badge-flip"}
   "paper-card"    {:label "paper-card" :cls "badge-fp"}
   "schema-only"   {:label "schema-only" :cls "badge-tn"}
   "hf-gated"      {:label "hf-gated" :cls "badge-closs"}})

(defn status-info
  "Returns {:label :short :cls :rank} for a status string or keyword."
  [status]
  (let [k (some-> status name)]
    (get status-meta k
         {:label (or k "Unknown") :short (or k "Unknown")
          :cls "status-pill-unknown" :rank 99})))

(defn example-source-info
  "Returns {:label :cls} for an example provenance source string."
  [src]
  (let [k (or (some-> src name) "schema-only")]
    (get source-meta k {:label k :cls "badge-tn"})))

(def default-datasets-filters
  {:status "all" :domain "all" :modality "all" :query ""})

(def default-examples-filters
  {:status "all" :modality "all" :query ""})

(def evaluator-dataset-ids
  #{"ag_news" "banking77" "goemotions" "jigsaw" "scienceqa_mm" "sst2"})

(defn evaluator-dataset?
  "Returns true when dataset id has a trained Evaluator bundle."
  ([ds-id] (evaluator-dataset? ds-id evaluator-dataset-ids))
  ([ds-id valid-ids]
   (boolean (and ds-id (contains? (or valid-ids evaluator-dataset-ids)
                                  (name ds-id))))))

(def ^:private label-overrides
  {"general-mm"       "General MM"
   "image+text"       "Image + Text"
   "audio+text"       "Audio + Text"
   "url+html"         "URL + HTML"
   "video+audio"      "Video + Audio"
   "video+audio+text" "Video + Audio + Text"
   "audio-only"       "Audio-Only"
   "image-only"       "Image-Only"
   "text-only"        "Text-Only"
   "omni-modal"       "Omni-Modal"
   "trust-safety"     "Trust & Safety"
   "misinfo-fraud"    "Misinfo & Fraud"
   "text-baseline"    "Text Baseline"
   "crisis"           "Crisis"
   "synthetic"        "Synthetic"})

(defn human-label
  "Formats kebab/snake/plus tokens into readable display labels."
  [v]
  (if-let [s (some-> v name not-empty)]
    (or (get label-overrides (str/lower-case s))
        (->> (str/split s #"[-_+]")
             (map str/capitalize)
             (str/join " ")))
    "—"))

(defn- valid-pos-num?
  [x]
  (and (number? x) (not (js/isNaN x)) (js/isFinite x) (>= x 0)))

(defn format-duration
  "Formats seconds into compact units (1.4s, 9.2m, 8.7h, 13.4d) or em dash."
  [sec]
  (if-not (valid-pos-num? sec)
    "—"
    (let [s (double sec)]
      (cond
        (< s 60.0)    (str (.toFixed s 1) "s")
        (< s 3600.0)  (str (.toFixed (/ s 60.0) 1) "m")
        (< s 86400.0) (str (.toFixed (/ s 3600.0) 1) "h")
        :else         (str (.toFixed (/ s 86400.0) 1) "d")))))

(defn format-bytes
  "Formats byte counts into B, KB, MB, or GB (or em dash for nil/invalid)."
  [b]
  (if-not (valid-pos-num? b)
    "—"
    (let [n (double b)
          kb 1024.0
          mb (* 1024.0 kb)
          gb (* 1024.0 mb)]
      (cond
        (< n kb) (str (js/Math.round n) " B")
        (< n mb) (str (.toFixed (/ n kb) 1) " KB")
        (< n gb) (str (.toFixed (/ n mb) 1) " MB")
        :else    (str (.toFixed (/ n gb) 2) " GB")))))

(defn format-int
  "Formats an integer with comma thousands separators or em dash."
  [n]
  (if (and (number? n) (js/isFinite n))
    (.toLocaleString (js/Math.round (double n)) "en-US")
    "—"))

(defn format-rate
  "Formats items/sec throughput cleanly."
  [ips]
  (if-not (valid-pos-num? ips)
    "—"
    (let [r (double ips)]
      (cond
        (>= r 100.0) (str (.toFixed r 0) "/s")
        (>= r 10.0)  (str (.toFixed r 1) "/s")
        :else        (str (.toFixed r 2) "/s")))))

(defn dataset-emb-bytes
  "Returns total committed embedding bytes across all embeddings of a dataset."
  [ds]
  (reduce (fn [acc emb]
            (let [b (:bytes emb)]
              (if (valid-pos-num? b) (+ acc (double b)) acc)))
          0.0
          (:embeddings ds)))

(defn projection-for
  "Selects :full or :sample_10k projection map for dataset ds."
  [ds proj-mode]
  (let [p (:projections ds)]
    (if (= proj-mode :sample_10k)
      (or (:sample_10k p) (:full p))
      (or (:full p) (:sample_10k p)))))

(defn- status-match?
  [ds-status filter-status]
  (let [ds-s (some-> ds-status name)
        f-s (or (some-> filter-status name) "all")]
    (cond
      (= f-s "all") true
      (= f-s "needs-wrapper") (contains? #{"needs-wrapper-audio"
                                           "needs-wrapper-video"} ds-s)
      :else (= ds-s f-s))))

(defn- comment-search-tokens
  [comments]
  (mapcat (fn [c]
            (concat [(:body c) (:author c)]
                    (map name (:tags c))))
          comments))

(defn- dataset-search-blob
  [ds]
  (->> (concat [(:id ds) (:name ds) (:domain ds) (:modality ds)
                (human-label (:domain ds)) (human-label (:modality ds))
                (:task_schema ds) (:license ds) (:access ds)]
               (:aliases ds)
               (:caveats ds)
               (comment-search-tokens (:comments ds))
               (map :path (:embeddings ds)))
       (remove nil?)
       (str/join " ")
       str/lower-case))

(defn- query-matches?
  [ds q]
  (if (str/blank? q)
    true
    (let [blob (dataset-search-blob ds)
          tokens (remove str/blank? (str/split q #"\s+"))]
      (every? #(str/includes? blob %) tokens))))

(defn filter-datasets
  "Filters datasets by status, domain, modality, and case-insensitive query."
  [datasets {:keys [status domain modality query]
             :or {status "all" domain "all" modality "all" query ""}}]
  (let [q (str/lower-case (str/trim (or query "")))
        dom (or (some-> domain name) "all")
        mod-f (or (some-> modality name) "all")]
    (into []
          (filter (fn [ds]
                    (and (status-match? (:status ds) status)
                         (or (= dom "all") (= (some-> (:domain ds) name) dom))
                         (or (= mod-f "all")
                             (= (some-> (:modality ds) name) mod-f))
                         (query-matches? ds q))))
          datasets)))

(defn- sort-val-num
  [v missing-val]
  (if (and (number? v) (js/isFinite v)) (double v) missing-val))

(defn- comparator-key
  [sort-key proj-mode ds]
  (case sort-key
    :rows       [(- (sort-val-num (:n_rows ds) -1.0))
                 (str/lower-case (str (:name ds)))]
    :t4         [(sort-val-num (:t4_sec (projection-for ds proj-mode)) 1e18)
                 (str/lower-case (str (:name ds)))]
    :cpu        [(sort-val-num (:cpu_sec (projection-for ds proj-mode)) 1e18)
                 (str/lower-case (str (:name ds)))]
    :name       [(str/lower-case (str (:name ds)))]
    :embeddings [(- (dataset-emb-bytes ds))
                 (- (count (:embeddings ds)))
                 (str/lower-case (str (:name ds)))]
    [(:rank (status-info (:status ds)))
     (str/lower-case (str (:name ds)))]))

(defn sort-datasets
  "Sorts datasets by :status, :rows, :t4, :cpu, :name, or :embeddings."
  ([datasets sort-key] (sort-datasets datasets sort-key :full))
  ([datasets sort-key proj-mode]
   (vec (sort-by #(comparator-key sort-key proj-mode %) datasets))))

(defn- kpi-bucket
  [st]
  (case st
    "trained-embedded"     :trained-embedded
    "benchmarked-external" :benchmarked-external
    "ready-image-text"     :ready-image-text
    "ready-image-only"     :ready-image-only
    "needs-wrapper-audio"  :needs-wrapper
    "needs-wrapper-video"  :needs-wrapper
    "excluded-trap"        :excluded-trap
    :other))

(defn catalog-kpis
  "Aggregates status counts, committed embedding bytes, and embedded rows."
  [datasets]
  (reduce
   (fn [acc ds]
     (let [st (some-> (:status ds) name)
           eb (dataset-emb-bytes ds)
           rows (if (and (= st "trained-embedded")
                         (valid-pos-num? (:n_rows ds)))
                  (double (:n_rows ds))
                  0.0)]
       (-> acc
           (update :total inc)
           (update (kpi-bucket st) inc)
           (update :total-emb-bytes + eb)
           (update :total-emb-rows + rows))))
   {:total 0 :trained-embedded 0 :benchmarked-external 0
    :ready-image-text 0 :ready-image-only 0 :needs-wrapper 0
    :excluded-trap 0 :other 0 :total-emb-bytes 0.0 :total-emb-rows 0.0}
   datasets))

(defn unique-field-values
  "Returns sorted distinct string values for field k across datasets."
  [datasets k]
  (->> datasets
       (keep #(some-> (get % k) name))
       distinct
       sort
       vec))

(defn escape-edn-str
  "Escapes backslash, double-quote, newline, CR, and tab for valid EDN."
  [s]
  (-> (str (or s ""))
      (str/replace "\\" "\\\\")
      (str/replace "\"" "\\\"")
      (str/replace "\n" "\\n")
      (str/replace "\r" "\\r")
      (str/replace "\t" "\\t")))

(defn- normalize-tag-token
  [raw]
  (let [cleaned (-> (str raw)
                    str/trim
                    str/lower-case
                    (str/replace #"^:" "")
                    (str/replace #"[^a-z0-9_-]+" "-")
                    (str/replace #"^-+|-+$" ""))]
    (when (seq cleaned) cleaned)))

(defn parse-tags-csv
  "Parses a comma-separated tags string into normalized tag strings."
  [raw]
  (->> (str/split (str (or raw "")) #",")
       (keep normalize-tag-token)
       distinct
       vec))

(defn format-comment-edn
  "Formats a drafted comment map into a valid Clojure EDN snippet."
  [{:keys [id author created-at body tags]}]
  (let [cid (if (str/blank? id) "note-new" (str/trim id))
        auth (if (str/blank? author) "reviewer" (str/trim author))
        ts (if (str/blank? created-at) "2026-12-19" (str/trim created-at))
        tag-vec (if (string? tags) (parse-tags-csv tags)
                    (vec (keep normalize-tag-token tags)))
        tag-edn (str "[" (str/join " " (map #(str ":" %) tag-vec)) "]")]
    (str "{:comment/id \"" (escape-edn-str cid) "\"\n"
         " :comment/author \"" (escape-edn-str auth) "\"\n"
         " :comment/created-at \"" (escape-edn-str ts) "\"\n"
         " :comment/body \"" (escape-edn-str (str/trim (or body ""))) "\"\n"
         " :comment/tags " tag-edn "}")))

(defn examples-for-dataset
  "Looks up example vector for dataset-id across string or keyword keys."
  [examples-by-dataset dataset-id]
  (if-not (and examples-by-dataset dataset-id)
    []
    (vec (or (get examples-by-dataset dataset-id)
             (get examples-by-dataset (keyword dataset-id))
             []))))

(defn filter-examples-datasets
  "Returns datasets that have examples matching status, modality, and query."
  [datasets examples-by-dataset
   {:keys [status modality query]
    :or {status "all" modality "all" query ""}}]
  (let [base (filter-datasets datasets {:status status
                                        :modality modality
                                        :query query})]
    (into []
          (filter #(pos? (count (examples-for-dataset examples-by-dataset
                                                      (:id %)))))
          base)))

(defn filters-active?
  "Returns true when any filter field differs from 'all' or query is non-blank."
  [filters]
  (let [{:keys [status domain modality query]} filters]
    (boolean
     (or (and status (not= (name status) "all"))
         (and domain (not= (name domain) "all"))
         (and modality (not= (name modality) "all"))
         (not (str/blank? (or query "")))))))

(defn status-counts
  "Returns map of status key -> count including 'all' and 'needs-wrapper'."
  [datasets]
  (let [by-st (frequencies (keep #(some-> (:status %) name) datasets))
        audio (get by-st "needs-wrapper-audio" 0)
        video (get by-st "needs-wrapper-video" 0)]
    (assoc by-st
           "all" (count datasets)
           "needs-wrapper" (+ audio video))))

(defn status-options-with-counts
  "Builds status <select> options with counts and audio/video sub-wrappers."
  [datasets]
  (let [cnts (status-counts datasets)
        entries [["all" "All"]
                 ["trained-embedded" "Trained"]
                 ["benchmarked-external" "Benchmarked"]
                 ["ready-image-text" "Ready I+T"]
                 ["ready-image-only" "Image-Only"]
                 ["needs-wrapper" "Needs Wrapper (All)"]
                 ["needs-wrapper-audio" "Needs Wrapper · Audio"]
                 ["needs-wrapper-video" "Needs Wrapper · Video"]
                 ["excluded-trap" "Excluded"]]]
    (mapv (fn [[k lbl]]
            [k (str lbl " (" (get cnts k 0) ")")])
          entries)))

(defn prev-next-id
  "Returns {:prev :next :index :total} for current-id within ordered ids."
  [ids current-id]
  (let [v (vec ids)
        n (count v)
        idx (if (some? current-id) (.indexOf v current-id) -1)]
    (if (or (zero? n) (neg? idx))
      {:prev nil :next nil :index nil :total n}
      {:prev (when (pos? idx) (nth v (dec idx)))
       :next (when (< idx (dec n)) (nth v (inc idx)))
       :index idx
       :total n})))

(defn resolve-examples-shown
  "Derives shown datasets from matching, preventing stale phantom cards."
  [matching selected-id]
  (let [matched-hit (when selected-id
                      (some #(when (= (:id %) selected-id) %) matching))
        stale? (and (some? selected-id) (nil? matched-hit))]
    {:shown (if matched-hit [matched-hit] (vec matching))
     :effective-id (when matched-hit selected-id)
     :stale? stale?
     :focused matched-hit}))

