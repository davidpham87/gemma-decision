(ns gemma-decision.catalog-schema
  "Portable Malli schema helpers for the gemma-decision dataset catalog.

  Usage with Babashka (bb) or Clojure CLI (clj) when metosin/malli is on
  the classpath:
    bb -e '(load-file \"data/catalog/schema.cljc\")
           (require (quote [gemma-decision.catalog-schema :as cs])
                    (quote [clojure.edn :as edn]))
           (let [s (cs/load-schema (edn/read-string
                                     (slurp \"data/catalog/schema.edn\")))
                 c (edn/read-string (slurp \"data/catalog/datasets.edn\"))]
             (prn (cs/validate-catalog s c)))'"
  (:require [malli.core :as m]
            [malli.error :as me]
            #?(:clj [clojure.edn :as edn])
            #?(:cljs [cljs.reader :as edn])))

(defn load-schema
  "Compile a Malli schema from EDN data or a raw EDN string."
  [schema-src]
  (let [form (if (string? schema-src)
               (edn/read-string schema-src)
               schema-src)]
    (m/schema form)))

(defn validate-catalog
  "Return true when catalog satisfies schema."
  [schema catalog]
  (m/validate schema catalog))

(defn explain-catalog
  "Return humanized Malli validation errors, or nil when valid."
  [schema catalog]
  (some-> (m/explain schema catalog)
          (me/humanize)))

(defn- append-dataset-comment
  [dataset-id comment-map ds]
  (if (= dataset-id (:dataset/id ds))
    (update ds :dataset/comments (fnil conj []) comment-map)
    ds))

(defn add-comment
  "Return a new catalog with comment-map appended.
  Pass nil as dataset-id to append a top-level catalog comment."
  [catalog dataset-id comment-map]
  (if (nil? dataset-id)
    (update catalog :catalog/comments (fnil conj []) comment-map)
    (update catalog :catalog/datasets
            #(mapv (partial append-dataset-comment dataset-id comment-map)
                   %))))

(defn filter-by-status
  "Return datasets whose :dataset/status matches status-kw or set."
  [catalog status-pred]
  (let [pred (if (set? status-pred) status-pred #{status-pred})]
    (filterv #(contains? pred (:dataset/status %))
             (:catalog/datasets catalog))))

(defn- tier-ips
  [hw-map tier]
  (case tier
    :short (:short-text-ips hw-map)
    :medium (:medium-text-ips hw-map)
    :long (:long-text-ips hw-map)
    :none nil
    nil))

(defn- img-ips
  [hw-map diagram?]
  (if (and diagram? (:img-diagram-vt70-ips hw-map))
    (:img-diagram-vt70-ips hw-map)
    (:img-vt70-ips hw-map)))

(defn project-embed-sec
  "Project Stage-1 embedding seconds from baselines for one hardware tier.
  opts may contain :text-tier, :n-images-per-row, :diagram?, :vt-mult."
  [baselines hw-key n-rows opts]
  (let [{:keys [text-tier n-images-per-row diagram? vt-mult]
         :or {text-tier :none n-images-per-row 0 diagram? false vt-mult 1.0}}
        opts
        hw (get baselines (if (#{:a100-5x :a100-8x} hw-key) :t4 hw-key))
        t-rate (tier-ips hw text-tier)
        i-rate (img-ips hw diagram?)
        t-sec (if t-rate (/ (double n-rows) t-rate) 0.0)
        i-sec (if (and i-rate (pos? n-images-per-row))
                (/ (* (double n-rows) n-images-per-row vt-mult) i-rate)
                0.0)
        base (+ t-sec i-sec)]
    (case hw-key
      :a100-5x (/ base (get-in baselines [:a100 :speedup-low] 5.0))
      :a100-8x (/ base (get-in baselines [:a100 :speedup-high] 8.0))
      base)))
