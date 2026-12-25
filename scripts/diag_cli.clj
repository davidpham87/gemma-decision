#!/usr/bin/env bb
(ns diag-cli
  "Agentic Babashka CLI for inspecting decision model audit bundles.
   Backed by shared pure CLJC engine audit.diag-core.
   Usage:
     bb -cp webapp/src:scripts scripts/diag_cli.clj
        [--models f1,f2 | --dir dir] <subcommand> [args] [--format json|md|edn]"
  (:require [audit.diag-core :as dc]
            [babashka.fs :as fs]
            [cheshire.core :as json]
            [clojure.pprint :as pp]
            [clojure.string :as str]
            [generate-policy-tree-report :as rpt]))

(defn- parse-int-opt
  [s flag]
  (try (Integer/parseInt (str s))
       (catch Exception _
         (throw (ex-info (str "Invalid integer for " flag ": " s) {:flag flag})))))

(defn- require-val
  [flag v]
  (when (or (nil? v) (str/starts-with? (str v) "--"))
    (throw (ex-info (str "Flag requires a value: " flag) {:flag flag})))
  v)

(defn- apply-flag
  [opts k v]
  (let [val (require-val k v)]
    (case k
      "--models"   (update opts :models into (str/split val #","))
      "--dir"      (assoc opts :dir val)
      "--format"   (assoc opts :format val)
      "--which"    (assoc opts :which val)
      "--tree-idx" (assoc opts :tree-idx (parse-int-opt val k))
      "--iter"     (assoc opts :iter (parse-int-opt val k))
      "--kind"     (assoc opts :kind val)
      "--output"   (assoc opts :output val)
      nil)))

(defn parse-cli-args
  "Parses flags (in any position) and positional subcommand arguments."
  [args]
  (loop [xs args
         opts {:models [] :dir nil :format "json" :which "final"
               :tree-idx 0 :iter nil :kind "all" :output nil :pos []}]
    (if (empty? xs)
      (let [[cmd & rest-pos] (:pos opts)]
        (assoc opts :cmd cmd :cmd-args (vec rest-pos)))
      (let [[k v & more] xs]
        (if-let [next-opts (when (str/starts-with? (str k) "--")
                             (apply-flag opts k v))]
          (recur more next-opts)
          (if (str/starts-with? (str k) "--")
            (throw (ex-info (str "Unknown flag: " k) {:flag k}))
            (recur (rest xs) (update opts :pos conj k))))))))

(defn resolve-model-files
  "Resolves bundle JSON paths from --models and/or --dir."
  [{:keys [models dir]}]
  (let [from-dir (when dir
                   (->> (fs/glob dir "*_audit_bundle.json")
                        (map str)
                        sort))
        all-files (->> (concat models from-dir)
                       (remove str/blank?)
                       distinct
                       vec)]
    (when (empty? all-files)
      (throw (ex-info "No model bundles specified (use --models or --dir)" {})))
    all-files))

(defn load-bundles
  "Loads bundle maps keyed by dataset_id (or filename stem)."
  [files]
  (mapv (fn [p]
          (let [b (json/parse-string (slurp p) true)
                ds-id (or (get-in b [:meta :dataset_id])
                          (str/replace (fs/file-name p) #"_audit_bundle\.json$" ""))]
            {:id ds-id :path p :bundle b}))
        files))

(defn- ensure-malli!
  []
  (try
    (require '[malli.core])
    (catch Exception _
      (require '[babashka.deps :as deps])
      ((resolve 'babashka.deps/add-deps)
       '{:mvn/repos {"central"
                     {:url "https://maven.aliyun.com/repository/central"}}
         :deps {metosin/malli {:mvn/version "0.16.4"}}}))))

(defn- eval-validate-cmd
  [id bundle]
  (ensure-malli!)
  (let [validate-fn (requiring-resolve 'audit.diag-schema/validate-bundle)
        res (validate-fn bundle)]
    {:dataset_id id
     :ok? (:ok? res)
     :error_count (:error-count res)
     :errors (:errors res)
     :schema_version (:schema-version res)}))

(defn- eval-policy-cmd
  [{:keys [which]} bundle]
  (case which
    "original" (dc/policy-summary (:v0_policy bundle))
    "diff"     (dc/policy-diff (:v0_policy bundle) (:final_policy bundle))
    (dc/policy-summary (:final_policy bundle))))

(defn- eval-one-model
  [{:keys [cmd cmd-args tree-idx iter kind] :as opts} {:keys [id bundle]}]
  (let [data (case cmd
               "summary"  (dc/bundle-summary bundle)
               "policy"   (eval-policy-cmd opts bundle)
               "tree"     (dc/tree-summary bundle tree-idx)
               "node"     (let [nid (first cmd-args)]
                            (when (str/blank? nid)
                              (throw (ex-info "node subcommand requires <node-id>" {})))
                            (dc/node-diagnostics bundle nid))
               "errors"   (dc/iteration-errors bundle {:iter iter :kind kind})
               "sample"   (dc/find-sample bundle
                                          (when-let [r (first cmd-args)]
                                            (parse-int-opt r "row-idx")))
               "validate" (eval-validate-cmd id bundle)
               (throw (ex-info (str "Unknown subcommand: " cmd) {:cmd cmd})))]
    {:id id :data data}))

(defn- format-validate-md
  [{:keys [dataset_id ok? error_count schema_version errors]}]
  (str "## Schema Validation (" dataset_id ")\n"
       "- ok?: `" ok? "` · error_count: " error_count
       " · schema_version: `" schema_version "`"
       (when (seq errors)
         (str "\n" (str/join "\n"
                             (map #(str "- `" (:path %) "`: " (:message %))
                                  (take 10 errors)))))))

(defn- format-md-entry
  [{:keys [cmd which]} {:keys [id data]}]
  (let [hdr (str "# " id "\n\n")]
    (str hdr
         (case cmd
           "policy"   (dc/format-policy-md data which)
           "tree"     (if data (dc/format-tree-md data) "_No tree at index._")
           "node"     (dc/format-node-md data)
           "errors"   (dc/format-errors-md data)
           "sample"   (if data (dc/format-sample-md data) "_Sample not found._")
           "validate" (format-validate-md data)
           (pr-str data)))))

(defn render-output
  "Formats command results as json, md, or edn."
  [{:keys [cmd format] :as opts} entries]
  (let [payload (if (= 1 (count entries))
                  (:data (first entries))
                  {:models (mapv (fn [{:keys [id data]}]
                                   {:dataset_id id :result data})
                                 entries)})]
    (case format
      "edn"  (with-out-str (pp/pprint payload))
      "md"   (if (= cmd "summary")
               (dc/format-summary-md (map :data entries))
               (str/join "\n\n---\n\n" (map #(format-md-entry opts %) entries)))
      (json/generate-string payload {:pretty true}))))

(defn- run-render-html!
  [{:keys [output format]} loaded]
  (when (str/blank? output)
    (throw (ex-info "render-html requires --output <path>" {})))
  (let [by-id (into (sorted-map) (map (juxt :id :bundle)) loaded)
        res (rpt/write-bundles-html! by-id output nil)]
    (case format
      "edn" (pr-str res)
      "md"  (str "Wrote `" (:output res) "` (" (:bytes res) " bytes, "
                 (:datasets res) " datasets).")
      (json/generate-string res {:pretty true}))))

(defn run-cli
  "Executes the parsed CLI command and returns output string."
  [args]
  (let [opts (parse-cli-args args)
        loaded (load-bundles (resolve-model-files opts))]
    (if (= "render-html" (:cmd opts))
      (run-render-html! opts loaded)
      (render-output opts (mapv #(eval-one-model opts %) loaded)))))

(when (= *file* (System/getProperty "babashka.file"))
  (try
    (println (run-cli *command-line-args*))
    (catch Exception e
      (binding [*out* *err*]
        (println "ERROR:" (.getMessage e)))
      (System/exit 1))))
