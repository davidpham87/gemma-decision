(ns audit.router-test
  "Unit and round-trip tests for audit.router hash parsing and formatting."
  (:require [audit.router :as router]
            [cljs.test :refer [deftest is testing]]))

(deftest parse-format-roundtrip-test
  (testing "every route round-trips cleanly with and without dataset IDs"
    (doseq [tab router/route-order]
      (let [h (router/format-hash tab)]
        (is (= {:tab tab :ds nil} (router/parse-hash h))))
      (doseq [ds-id ["goemotions" "ag_news" "QCRI/CrisisMMD" "foo bar"]]
        (let [h (router/format-hash tab ds-id)]
          (is (= {:tab tab :ds ds-id} (router/parse-hash h))))))))

(deftest slashed-id-encoding-test
  (testing "encodes slashes in dataset IDs and decodes raw or encoded hashes"
    (is (= "#examples?ds=QCRI%2FCrisisMMD"
           (router/format-hash :examples "QCRI/CrisisMMD")))
    (is (= {:tab :examples :ds "QCRI/CrisisMMD"}
           (router/parse-hash "#examples?ds=QCRI%2FCrisisMMD")))
    (is (= {:tab :examples :ds "QCRI/CrisisMMD"}
           (router/parse-hash "#examples?ds=QCRI/CrisisMMD")))))

(deftest unknown-and-empty-hash-test
  (testing "empty, bare, and unknown hashes safely default to :audit"
    (doseq [h ["" nil "#" "###" "#unknown" "#unknown?ds=jigsaw"]]
      (is (= {:tab :audit :ds nil} (router/parse-hash h))
          (str "hash=" (pr-str h))))))

(deftest malformed-percent-hash-test
  (testing "malformed percent encoding does not throw"
    (let [res (router/parse-hash "#catalog?ds=%E0%A4%A")]
      (is (= :catalog (:tab res)))
      (is (string? (:ds res))))))

(deftest route-meta-text-test
  (testing "titles, subtitles, doc titles, and announcements reflect active tab"
    (is (= "Multimodal Catalog · Dataset Examples"
           (router/route-title :examples)))
    (is (= "gemma-decision · 6-Dataset Evaluator"
           (router/route-title :datasets)))
    (is (= "Multimodal Catalog · 65 datasets · 123 previews"
           (router/route-subtitle :examples {:catalog-count 65
                                             :examples-count 123})))
    (is (= "goemotions · Dataset Examples · gemma-decision Auditor"
           (router/route-document-title :examples "goemotions")))
    (is (= "Viewing Dataset Examples (65) — goemotions"
           (router/route-announcement :examples "goemotions")))
    (is (= "Viewing WebGL Audit"
           (router/route-announcement :audit nil)))))
