package offline;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.File;
import java.io.FileReader;
import java.io.FileWriter;
import java.io.PrintWriter;
import java.util.HashMap;

import pca.DetectionResult;
import pca.PCA;
import pca.PCADetection;
import pca.PCATrain;

/**
 * ADDED FOR THE COMMON HDFS EVALUATION (PCA vs. LogLLM). The SOSP'09 PCA
 * detector, unchanged, with training and detection on separate blocks:
 *
 *   1. Train (pca.PCATrain) on the training matrix only, without labels. As in
 *      the paper, the fit is unsupervised and includes anomalous blocks; only
 *      the test blocks are held out. TF-IDF weights (IDF), column means, k (95%
 *      of variance) and the threshold Q_alpha (alpha = 0.001) are all computed
 *      from the training matrix and saved in the model.
 *   2. Detect (pca.PCADetection) on the test matrix. Each block is transformed
 *      with the saved training IDF and means; abnormal if SPE > Q_alpha. No test
 *      label is used.
 *   3. Score against the test labels (LogHub anomaly_label.csv, as in LogLLM's
 *      test.csv): TP, FP, TN, FN, precision, recall, F1 at block level.
 *
 * Optional: with the authors' nameIndex.txt and mlabel.txt, detections are also
 * broken down by anomaly category, in the layout of the paper's Table 7 (the
 * authors' labels agree with LogHub's on every block; the scores above use
 * LogHub's).
 *
 * Outputs in <output dir>:
 *     pca_model_common_norm<N>             the trained model
 *     pca_common_predictions_norm<N>.csv   BlockId,label,prediction,spe (1 = anomaly)
 *     common_report_norm<N>.txt            k, Q_alpha, confusion matrix, P/R/F1, times
 *
 * usage: offline.RunPCACommon <train matrix> <test matrix> <test labels csv> <normalization 0-3> <output dir> [nameIndex.txt mlabel.txt]
 */
public class RunPCACommon {

	public static void main(String[] args) throws Exception {
		if (args.length != 5 && args.length != 7) {
			System.err.println("usage: offline.RunPCACommon <train matrix> <test matrix> <test labels csv> <normalization 0-3> <output dir> [nameIndex.txt mlabel.txt]");
			System.exit(1);
		}
		File trainMatrix = new File(args[0]);
		File testMatrix = new File(args[1]);
		File testLabels = new File(args[2]);
		int norm = Integer.parseInt(args[3]);
		File outDir = new File(args[4]);
		outDir.mkdirs();
		HashMap<String, int[]> categories = args.length == 7
				? RunPCA.loadLabelsById(new File(args[5]), new File(args[6])) : null;

		// test labels: BlockId,Label
		HashMap<String, Integer> labels = new HashMap<String, Integer>();
		BufferedReader lr = new BufferedReader(new FileReader(testLabels));
		String line = lr.readLine(); // header
		while ((line = lr.readLine()) != null) {
			line = line.trim();
			if (line.length() == 0)
				continue;
			String[] t = line.split(",");
			labels.put(t[0], Integer.parseInt(t[1].trim()));
		}
		lr.close();

		// ---- 1. train on the training matrix only ----
		String modelName = "pca_model_common_norm" + norm;
		long t0 = System.currentTimeMillis();
		PCATrain.logfile = trainMatrix;
		PCATrain.outFileName = modelName;   // written next to the matrix; moved below
		PCATrain.normalization = norm;
		PCATrain.alpha = 0.001;             // paper Section 5
		PCATrain.dominate_space = 0.95;     // paper Section 5 / Table 5
		PCATrain.main(new String[0]);
		long trainMs = System.currentTimeMillis() - t0;
		File modelFile = new File(trainMatrix.getAbsoluteFile().getParentFile(), modelName);
		File modelOut = new File(outDir, modelName);
		if (!modelFile.getAbsoluteFile().equals(modelOut.getAbsoluteFile())) {
			modelOut.delete();
			if (!modelFile.renameTo(modelOut))
				modelOut = modelFile;
		}
		PCA model = new PCA(modelOut.getAbsolutePath());

		// ---- 2. detect on the test matrix ----
		long t1 = System.currentTimeMillis();
		PCADetection detect = new PCADetection(modelOut.getAbsolutePath());
		PrintWriter pred = new PrintWriter(new BufferedWriter(new FileWriter(new File(outDir, "pca_common_predictions_norm" + norm + ".csv"))));
		pred.println("BlockId,label,prediction,spe");
		int[] actual = new int[RunPCA.NAMES.length], detected = new int[RunPCA.NAMES.length], fpCat = new int[RunPCA.FP_NAMES.length];
		long rows = 0, tp = 0, fp = 0, tn = 0, fn = 0, unlabeled = 0;
		BufferedReader m = new BufferedReader(new FileReader(testMatrix));
		while ((line = m.readLine()) != null) {
			line = line.trim();
			if (line.length() == 0 || line.startsWith("%"))
				continue;
			DetectionResult r = detect.isAbnormal(line);
			rows++;
			String id = r.getIdentifier().startsWith("%") ? r.getIdentifier().substring(1) : r.getIdentifier();
			Integer y = labels.get(id);
			if (y == null) {
				unlabeled++;
				continue;
			}
			boolean alarm = r.isAbnormal();
			pred.println(id + "," + y + "," + (alarm ? 1 : 0) + "," + r.getSpe());
			if (y != 0) {
				if (alarm) tp++; else fn++;
			} else {
				if (alarm) fp++; else tn++;
			}
			if (categories != null) {
				int[] cat = categories.get("%" + id);
				if (cat != null) {
					if (cat[0] != 0) {
						int k = RunPCA.find(RunPCA.CODES, cat[1]);
						actual[k]++;
						if (alarm) detected[k]++;
					} else if (alarm) {
						fpCat[RunPCA.find(RunPCA.FP_CODES, cat[1])]++;
					}
				}
			}
		}
		m.close();
		pred.close();
		long detectMs = System.currentTimeMillis() - t1;

		// ---- 3. report ----
		String[] normNames = {"raw counts", "term frequency (paper 'Raw')", "original TFIDF.java", "paper TF-IDF"};
		double p = tp / (double) Math.max(tp + fp, 1), rc = tp / (double) Math.max(tp + fn, 1);
		double f1 = 2 * p * rc / Math.max(p + rc, 1e-12);
		StringBuilder sb = new StringBuilder();
		sb.append(String.format("=== PCA (SOSP'09) on a common train/test split, normalization=%d (%s) ===%n", norm, normNames[norm]));
		sb.append(String.format("training matrix : %s%n", trainMatrix.getPath()));
		sb.append(String.format("test matrix     : %s%n", testMatrix.getPath()));
		sb.append(String.format("k (principal components, 95%% of variance) = %d%n", model.getNumPC()));
		sb.append(String.format("Q_alpha (threshold, alpha = 0.001)         = %.6f%n", model.getThreshold()));
		sb.append(String.format("test blocks scored = %d%s%n%n", rows - unlabeled, unlabeled > 0 ? "   (rows without a label: " + unlabeled + ")" : ""));
		sb.append(String.format("TP = %d   FP = %d   TN = %d   FN = %d%n", tp, fp, tn, fn));
		sb.append(String.format("precision = %.4f   recall = %.4f   F1 = %.4f%n%n", p, rc, f1));
		sb.append(String.format("training time  = %.1f s (PCA fit on the training matrix)%n", trainMs / 1000.0));
		sb.append(String.format("detection time = %.1f s (all test blocks)%n", detectMs / 1000.0));
		sb.append(String.format("hardware       = %s, %d cores, Java %s, max heap %d MB%n%n",
				System.getProperty("os.name"), Runtime.getRuntime().availableProcessors(),
				System.getProperty("java.version"), Runtime.getRuntime().maxMemory() >> 20));
		if (categories != null) {
			sb.append("Test anomalies by category (authors' categories, paper Table 7 layout)\n");
			sb.append(String.format("%-50s %8s %10s%n", "Anomaly description", "Actual", "Detected"));
			for (int i = 0; i < RunPCA.NAMES.length; i++)
				sb.append(String.format("%-50s %8d %10d%n", RunPCA.NAMES[i], actual[i], detected[i]));
			sb.append(String.format("%n%-50s %10s%n", "False positive description", "Count"));
			for (int i = 0; i < RunPCA.FP_NAMES.length; i++)
				sb.append(String.format("%-50s %10d%n", RunPCA.FP_NAMES[i], fpCat[i]));
		}
		PrintWriter rep = new PrintWriter(new BufferedWriter(new FileWriter(new File(outDir, "common_report_norm" + norm + ".txt"))));
		rep.print(sb);
		rep.close();
		System.out.print(sb);
	}
}
