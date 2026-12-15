package offline;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.File;
import java.io.FileReader;
import java.io.FileWriter;
import java.io.PrintWriter;
import java.util.HashMap;

import pca.DetectionResult;
import pca.PCADetection;
import pca.PCATrain;

/**
 * ADDED FOR THE SOSP'09 REPLICATION. Paper step 4 (Section 5), PCA anomaly
 * detection, plus the evaluation of Table 7.
 *
 *  1. Trains PCA with the authors' pca.PCATrain:
 *       - k = number of principal components that capture 95% of the variance
 *         (Section 5, Table 5);
 *       - threshold Q_alpha from the Q-statistic, alpha = 0.001 (Section 5).
 *  2. Classifies every row with the authors' pca.PCADetection:
 *       abnormal if SPE = ||(I - PP^T) y||^2 > Q_alpha   (Eq. 1).
 *  3. Scores the result against the manual labels (mlabel.txt) in the layout of
 *     Table 7, one row of the matrix at a time. The paper's totals (16,916 actual
 *     anomalies) count all 575,139 rows, including 78 duplicate block ids, so the
 *     scoring is per row. (online.PCACountDetection, written for the online demo,
 *     merges duplicate ids and so reports up to 78 fewer.)
 *
 * normalization (pca.PCA):
 *     0 = raw counts
 *     1 = term frequency: each row divided by its total count  -> paper "Raw" column
 *     2 = original TFIDF.java implementation (as released)
 *     3 = TF-IDF as defined in the paper, Section 5          -> paper "TF-IDF" column
 *
 * Outputs in <output dir>:
 *     pca_model_norm<N>         PCA model written by PCATrain
 *     detection_norm<N>.txt     block id, SPE, threshold, normal/abnormal per row
 *     table7_norm<N>.txt        Table 7 style report
 *
 * Labels are matched to rows in one of two ways:
 *   - by row position (default): for the released matrix (offline.PrepareMatrix),
 *     whose rows are in the same order as mlabel.txt. This is the paper's setting.
 *   - by block id (5th argument = nameIndex.txt): for a matrix rebuilt from the raw
 *     log by offline.ParseHDFSLog, which has one row per distinct block. For the 60
 *     blocks that appear more than once in nameIndex.txt, the label of the clean
 *     row (no trailing exception text) is used, so there are 16,838 anomalous blocks.
 *
 * usage: offline.RunPCA <matrix> <mlabel.txt or "none"> <normalization> <output dir> [nameIndex.txt]
 */
public class RunPCA {

	// Table 7 rows -> category codes in mlabel.txt.
	// mlabel.txt lines are "<label> <category>", label 1 = anomaly, 0 = normal.
	// The authors' category names are not in the released data; the mapping was
	// derived by matching the per-category counts to the "Actual" column of
	// Table 7. Every row matches exactly (e.g. 4,167 + 130 = 4,297 for row 1).
	static final String[] NAMES = {
		"Namenode not updated after deleting block",
		"Write exception client give up",
		"Write failed at beginning",
		"Replica immediately deleted",
		"Received block that does not belong to any file",
		"Redundant addStoredBlock",
		"Delete a block that no longer exists on data node",
		"Empty packet for block",
		"Receive block exception",
		"Replication Monitor timedout",
		"Other anomalies" };
	static final int[][] CODES = { {5,12}, {31}, {3}, {0}, {4}, {1}, {21}, {7}, {11,13}, {8},
		{9,10,16,17,18,19,20,22,23,24,25,27,28,30} };
	static final int[] PAPER_ACTUAL = {4297, 3225, 2950, 2809, 1240, 953, 724, 476, 89, 45, 108};
	static final int[] PAPER_RAW    = { 475, 3225, 2950, 2803,   20,  33,  18, 476, 89, 37,  91};
	static final int[] PAPER_TFIDF  = {4297, 3225, 2950, 2788, 1228, 953, 650, 476, 89, 45, 107};

	// false positives: label 0 with these categories
	static final String[] FP_NAMES = {
		"Normal background migration",
		"Multiple replica (for task / job desc files)",
		"Unknown reason" };
	static final int[][] FP_CODES = { {2}, {6,14,15,26}, {-1} };
	static final int[] PAPER_FP_RAW   = {1399, 372, 26};
	static final int[] PAPER_FP_TFIDF = {1397, 349, 0};

	/** block id ("%blk_x") -> {label, category}; the clean row wins for duplicated ids */
	static HashMap<String, int[]> loadLabelsById(File nameIndex, File mlabel) throws Exception {
		HashMap<String, int[]> map = new HashMap<String, int[]>();
		BufferedReader n = new BufferedReader(new FileReader(nameIndex));
		BufferedReader l = new BufferedReader(new FileReader(mlabel));
		String nl;
		while ((nl = n.readLine()) != null) {
			String[] lab = l.readLine().trim().split("\\s+");
			String[] t = nl.trim().split("\\s+");
			int[] v = { Integer.parseInt(lab[0]), Integer.parseInt(lab[1]) };
			boolean clean = (t.length == 1);
			if (clean || !map.containsKey(t[0]))
				map.put(t[0], v);
		}
		n.close();
		l.close();
		System.err.println("labels by block id: " + map.size() + " blocks");
		return map;
	}

	static int find(int[][] table, int code) {
		for (int i = 0; i < table.length; i++)
			for (int c : table[i])
				if (c == code)
					return i;
		return -1;
	}

	public static void main(String[] args) throws Exception {
		if (args.length != 4 && args.length != 5) {
			System.err.println("usage: offline.RunPCA <matrix> <mlabel.txt|none> <normalization 0-3> <output dir> [nameIndex.txt]");
			System.exit(1);
		}
		File matrix = new File(args[0]);
		File labels = args[1].equalsIgnoreCase("none") ? null : new File(args[1]);
		int norm = Integer.parseInt(args[2]);
		File outDir = new File(args[3]);
		HashMap<String, int[]> labelById = null;
		if (labels != null && args.length == 5) {
			labelById = loadLabelsById(new File(args[4]), labels);
		}
		outDir.mkdirs();
		String modelName = "pca_model_norm" + norm;

		// ---- 1. train with the authors' PCATrain (parameters from the paper) ----
		PCATrain.logfile = matrix;
		PCATrain.outFileName = modelName; // PCATrain writes it next to the matrix; moved below
		PCATrain.normalization = norm;
		PCATrain.alpha = 0.001;           // Section 5: alpha = 0.001
		PCATrain.dominate_space = 0.95;   // Section 5 / Table 5: 95% of variance
		PCATrain.main(new String[0]);
		File modelFile = new File(matrix.getAbsoluteFile().getParentFile(), modelName);
		File modelOut = new File(outDir, modelName);
		if (!modelFile.getAbsoluteFile().equals(modelOut.getAbsoluteFile())) {
			modelOut.delete();
			if (!modelFile.renameTo(modelOut))
				modelOut = modelFile;
		}

		// ---- 2. detect with the authors' PCADetection ----
		PCADetection detect = new PCADetection(modelOut.getAbsolutePath());
		BufferedReader m = new BufferedReader(new FileReader(matrix));
		BufferedReader l = (labels == null || labelById != null) ? null : new BufferedReader(new FileReader(labels));
		boolean scoring = labels != null;
		int unlabeled = 0;
		PrintWriter det = new PrintWriter(new BufferedWriter(new FileWriter(new File(outDir, "detection_norm" + norm + ".txt"))));

		int[] actual = new int[NAMES.length], detected = new int[NAMES.length], fp = new int[FP_NAMES.length];
		int rows = 0, alarms = 0, tp = 0, fpTotal = 0, actualTotal = 0;
		String line;
		while ((line = m.readLine()) != null) {
			line = line.trim();
			if (line.length() == 0 || line.startsWith("%"))
				continue;
			DetectionResult r = detect.isAbnormal(line);
			rows++;
			if (r.isAbnormal())
				alarms++;
			det.println(r.getIdentifier() + "\t" + r.getSpe() + "\t" + r.getThreshold() + "\t" + (r.isAbnormal() ? "abnormal" : "normal"));

			if (scoring) {
				int isAnomaly, code;
				if (labelById != null) {
					int[] lab = labelById.get(r.getIdentifier());
					if (lab == null) {
						unlabeled++;
						continue;
					}
					isAnomaly = lab[0];
					code = lab[1];
				} else {
					String[] lab = l.readLine().trim().split("\\s+");
					isAnomaly = Integer.parseInt(lab[0]);
					code = Integer.parseInt(lab[1]);
				}
				if (isAnomaly != 0) {
					actualTotal++;
					int k = find(CODES, code);
					actual[k]++;
					if (r.isAbnormal()) {
						detected[k]++;
						tp++;
					}
				} else if (r.isAbnormal()) {
					fpTotal++;
					fp[find(FP_CODES, code)]++;
				}
			}
		}
		m.close();
		det.close();
		if (l != null)
			l.close();

		// ---- 3. report ----
		PrintWriter rep = new PrintWriter(new BufferedWriter(new FileWriter(new File(outDir, "table7_norm" + norm + ".txt"))));
		String[] normNames = {"raw counts", "term frequency (paper 'Raw')", "original TFIDF.java", "paper TF-IDF"};
		boolean raw = (norm <= 1);
		int[] paperDet = raw ? PAPER_RAW : PAPER_TFIDF;
		int[] paperFp = raw ? PAPER_FP_RAW : PAPER_FP_TFIDF;
		String paperCol = raw ? "Paper Raw" : "Paper TF-IDF";

		StringBuilder sb = new StringBuilder();
		sb.append(String.format("=== PCA detection, normalization=%d (%s) ===%n", norm, normNames[norm]));
		sb.append(String.format("rows=%d  alarms=%d  (k and threshold Q_alpha: see 'Number of selected PC' / 'Threshold' above)%n", rows, alarms));
		sb.append(String.format("labels matched %s%s%n%n", labelById == null ? "by row position" : "by block id",
				unlabeled > 0 ? ", rows without a label: " + unlabeled : ""));
		if (scoring) {
			sb.append(String.format("%-50s %8s %8s %12s %10s%n", "Anomaly description", "Actual", "(paper)", paperCol, "This run"));
			int pa = 0, pd = 0;
			for (int i = 0; i < NAMES.length; i++) {
				sb.append(String.format("%-50s %8d %8d %12d %10d%n", NAMES[i], actual[i], PAPER_ACTUAL[i], paperDet[i], detected[i]));
				pa += PAPER_ACTUAL[i];
				pd += paperDet[i];
			}
			sb.append(String.format("%-50s %8d %8d %12d %10d%n%n", "Total", actualTotal, pa, pd, tp));
			sb.append(String.format("%-50s %12s %10s%n", "False positive description", paperCol, "This run"));
			int pf = 0;
			for (int i = 0; i < FP_NAMES.length; i++) {
				sb.append(String.format("%-50s %12d %10d%n", FP_NAMES[i], paperFp[i], fp[i]));
				pf += paperFp[i];
			}
			sb.append(String.format("%-50s %12d %10d%n%n", "Total", pf, fpTotal));
			double p = tp / (double) Math.max(tp + fpTotal, 1), rc = tp / (double) Math.max(actualTotal, 1);
			sb.append(String.format("precision=%.4f  recall=%.4f  F1=%.4f%n", p, rc, 2 * p * rc / Math.max(p + rc, 1e-12)));
		}
		rep.print(sb);
		rep.close();
		System.out.print(sb);
		System.out.println("model:      " + modelOut.getAbsolutePath());
		System.out.println("detections: " + new File(outDir, "detection_norm" + norm + ".txt").getAbsolutePath());
	}
}
