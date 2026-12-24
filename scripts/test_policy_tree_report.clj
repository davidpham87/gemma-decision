#!/usr/bin/env bb
(ns test-policy-tree-report
  "Unit and property-based checks for scripts/generate_policy_tree_report.clj."
  (:require [clojure.string :as str]
            [clojure.test :refer [deftest is run-tests]]
            [generate-policy-tree-report :as rpt]))

(def sample-judgments
  {"pd_a" {:kind "positive_description" :modality "img"
           :question "Does the chart truncate the y-axis?"
           :pos ["Truncated vertical axis"] :neg ["Origin-anchored axis"]
           :formula "softmax([pos, neg]/0.05)[0]"}
   "h_b"  {:kind "contrastive_head" :modality "txt"
           :question "Does caption exaggerate the trend?"
           :pos_label "Exaggerated claim" :neg_label "Neutral summary"
           :formula "sigmoid(w·x + b)"}
   "r_sub" {:kind "rubric" :question "Do cues flag distortion?"
            :children ["pd_a" "h_b"] :child_agg {:op "max" :params {}}}
   "r_top" {:kind "rubric" :question "Meet misleading policy?"
            :children ["r_sub"] :child_agg {:op "mean" :params {}}}})

(deftest topo-rubrics-bottom-up-test
  (is (= ["r_sub" "r_top"] (rpt/topo-rubrics sample-judgments))))

(deftest enrich-rubric-child-includes-question-and-criteria-test
  (let [by-id {"pd_a" {:score 0.81 :train_median 0.50}
               "h_b"  {:score 0.22 :train_median 0.50}}
        c-pd (rpt/enrich-rubric-child "pd_a" sample-judgments by-id)
        c-hd (rpt/enrich-rubric-child "h_b" sample-judgments by-id)]
    (is (= "Does the chart truncate the y-axis?" (:question c-pd)))
    (is (= ["Truncated vertical axis"] (:pos c-pd)))
    (is (= ["Origin-anchored axis"] (:neg c-pd)))
    (is (= "pos" (:pole_side c-pd)))
    (is (= "Does caption exaggerate the trend?" (:question c-hd)))
    (is (= "Exaggerated claim" (:pos_label c-hd)))
    (is (= "Neutral summary" (:neg_label c-hd)))
    (is (= "neg" (:pole_side c-hd)))))

(deftest enrich-path-step-includes-question-and-criteria-test
  (let [by-id {"r_sub" {:score 0.77 :train_median 0.50}}
        step {:node 0 :feature "r_sub" :score 0.77 :threshold 0.55 :direction "RIGHT (>)"}
        out (rpt/enrich-path-step step sample-judgments by-id)]
    (is (= "Do cues flag distortion?" (:question out)))
    (is (= ["pd_a" "h_b"] (:children out)))
    (is (= "max" (get-in out [:child_agg :op])))))

(deftest plugged-formula-invariants-test
  (doseq [op ["max" "mean" "top_k_mean" "logsumexp" "noisy_or"]]
    (let [s (rpt/format-plugged-formula op {:k 2 :tau 0.25 :alpha 0.85} [0.2 0.8 0.5] 0.65)]
      (is (str/includes? s op))
      (is (str/includes? s "0.6500")))))

(let [{:keys [fail error]} (run-tests 'test-policy-tree-report)]
  (when (pos? (+ fail error))
    (System/exit 1)))
