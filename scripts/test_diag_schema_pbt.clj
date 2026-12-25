#!/usr/bin/env bb
(try
  (require '[malli.core] '[clojure.test.check])
  (catch Exception _
    (require '[babashka.deps :as deps])
    (deps/add-deps
     '{:mvn/repos {"central"
                   {:url "https://maven.aliyun.com/repository/central"}}
       :deps {metosin/malli {:mvn/version "0.16.4"}
              org.clojure/test.check {:mvn/version "1.1.1"}}})))

(ns test-diag-schema-pbt
  "Babashka Malli generator + test.check PBT suite and live validation for
   audit.diag-schema across apo_50iter_vibe and apo_3ds audit bundles."
  (:require [audit.diag-schema :as ds]
            [babashka.fs :as fs]
            [cheshire.core :as json]
            [clojure.test :refer [deftest is run-tests testing]]
            [clojure.test.check :as tc]
            [clojure.test.check.generators :as gen]
            [clojure.test.check.properties :as prop]
            [malli.core :as m]
            [malli.generator :as mg]))

(def main-repo-root "/home/antigravity/davidpham87/gemma-decision")

(def live-bundle-dirs
  [(str main-repo-root "/results/apo_50iter_vibe")
   (str main-repo-root "/results/apo_3ds")
   (str main-repo-root "/webapp/public/data/apo_50iter_vibe")])

(defn- check-prop!
  [trials p]
  (let [res (tc/quick-check trials p)]
    (is (:pass? res) (str "PBT failed: " (pr-str res)))
    res))

(deftest schema-registry-completeness-test
  (let [reg (ds/schema-registry)
        expected [:RowProvenance :ChildAgg :EvidentialTriplet :JudgmentNode
                  :Policy :DecisionTree :Node2x2 :LooAuditRow
                  :SampleExplanation :FpFnAnalysis :IterationRecord
                  :AuditBundle]]
    (doseq [k expected]
      (is (contains? reg k) (str "Missing schema key: " k))
      (is (some? (m/schema (get reg k)))))))

(deftest generated-registry-schemas-valid-pbt-test
  (doseq [[k schema] (ds/schema-registry)]
    (testing (str "Generated instances validate for " k)
      (let [g (mg/generator schema {:size 4})]
        (check-prop! 12 (prop/for-all [x g] (m/validate schema x)))))))

(deftest open-map-accretion-pbt-test
  (testing "Extra unknown keys never break AuditBundle or Policy validation"
    (let [bg (mg/generator ds/AuditBundle {:size 3})
          kg (gen/fmap #(keyword (str "future_ext_" %)) gen/nat)]
      (check-prop!
       15
       (prop/for-all [b bg
                      extra-k kg
                      extra-v gen/string-alphanumeric]
         (let [b2 (-> b
                      (assoc extra-k extra-v)
                      (assoc-in [:meta extra-k] extra-v)
                      (assoc-in [:final_policy extra-k] {:v 2}))
               res (ds/validate-bundle b2)]
           (and (:ok? res)
                (zero? (:error-count res))
                (= "1.0" (:schema-version res))
                (nil? (ds/explain-bundle b2)))))))))

(deftest legacy-optional-fields-pbt-test
  (testing "Legacy bundles omitting fp_fn_analysis and native_id remain valid"
    (let [bg (mg/generator ds/AuditBundle {:size 3})]
      (check-prop!
       15
       (prop/for-all [b bg]
         (let [strip-it #(dissoc % :fp_fn_analysis)
               strip-ex #(dissoc % :native_id :content_hash :source_key)
               b2 (cond-> b
                    (vector? (:iterations b))
                    (update :iterations #(mapv strip-it %))
                    (vector? (:sample_explanations b))
                    (update :sample_explanations #(mapv strip-ex %)))
               res (ds/validate-bundle b2)]
           (and (:ok? res) (empty? (:errors res)))))))))

(deftest invalid-inputs-rejected-test
  (testing "Invalid ChildAgg, JudgmentNode, Policy, and AuditBundle fail"
    (let [bad-node {:kind "unknown_kind"}
          bad-agg {:kind "rubric" :child_agg {:op "k_of_n" :params {}}}
          bad-pol {:version 1 :judgments {}}
          bad-bun {:meta {:title "missing dataset_id"}
                   :v0_policy bad-pol
                   :final_policy bad-pol}]
      (is (false? (:ok? (ds/validate-judgment-node bad-node))))
      (is (false? (:ok? (ds/validate-judgment-node bad-agg))))
      (is (false? (:ok? (ds/validate-judgment-node
                         {:kind "positive_description"
                          :temperature ##NaN}))))
      (is (false? (:ok? (ds/validate-judgment-node
                         {:kind "positive_description"
                          :temperature ##Inf}))))
      (is (false? (:ok? (ds/validate-policy bad-pol))))
      (let [res (ds/validate-bundle bad-bun)]
        (is (false? (:ok? res)))
        (is (pos? (:error-count res)))
        (is (= (:error-count res) (count (:errors res))))
        (is (some? (ds/explain-bundle bad-bun)))))))

(defn- attach-evidential-payload
  [bundle op ev-map irrels]
  (let [ev-keys (select-keys ev-map
                             [:relevance :uncertainty :belief :disbelief])
        add-ev #(merge % ev-keys)]
    (-> bundle
        (assoc-in [:final_policy :judgments :ev_rubric]
                  {:kind "rubric" :children ["ev_leaf"]
                   :child_agg {:op op :params {:prior 0.5}}
                   :relevance_node "ev_rel"})
        (assoc-in [:final_policy :judgments :ev_leaf]
                  {:kind "positive_description"
                   :pos ["A"] :neg ["B"] :irrel irrels})
        (update :sample_explanations
                #(when (vector? %)
                   (mapv (fn [s]
                           (cond-> (add-ev s)
                             (vector? (:contributions s))
                             (update :contributions (partial mapv add-ev))))
                         %))))))

(deftest evidential-schema-and-consumer-contract-pbt-test
  (testing "rel_mean, rel_noisy_or, irrel, and EvidentialTriplet pass PBT"
    (let [bg (mg/generator ds/AuditBundle {:size 2})
          tg (mg/generator ds/EvidentialTriplet {:size 3})
          opg (gen/elements ["rel_mean" "rel_noisy_or"])
          ig (gen/vector gen/string-alphanumeric 0 3)]
      (check-prop!
       15
       (prop/for-all [b bg t tg op opg irrels ig]
         (let [ev {:relevance (:r t) :uncertainty (:u t)
                   :belief (:b t) :disbelief (:d t)}
               b2 (attach-evidential-payload b op ev irrels)
               res (ds/validate-bundle b2)]
           (and (m/validate ds/EvidentialTriplet (assoc t :extra_k 1))
                (:ok? res)
                (= (get-in b [:meta :dataset_id])
                   (get-in b2 [:meta :dataset_id])))))))))

(deftest live-audit-bundles-validation-test
  (doseq [dir live-bundle-dirs]
    (let [files (->> (fs/glob dir "*_audit_bundle.json") (map str) sort)]
      (is (>= (count files) 3) (str "Expected >=3 bundles in " dir))
      (doseq [p files]
        (let [b (json/parse-string (slurp p) true)
              res (ds/validate-bundle b)]
          (is (:ok? res)
              (str "Bundle failed validation: " p " -> "
                   (pr-str (take 5 (:errors res)))))
          (is (zero? (:error-count res)))
          (is (nil? (ds/explain-bundle b))))))))

(let [{:keys [fail error]} (run-tests 'test-diag-schema-pbt)]
  (when (pos? (+ fail error))
    (System/exit 1)))
