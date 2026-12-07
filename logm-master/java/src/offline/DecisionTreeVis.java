package offline;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.File;
import java.io.FileReader;
import java.io.FileWriter;
import java.io.PrintWriter;
import java.util.ArrayList;

import weka.classifiers.trees.J48;
import weka.core.Attribute;
import weka.core.FastVector;
import weka.core.Instance;
import weka.core.Instances;

/**
 * ADDED FOR THE SOSP'09 REPLICATION. Paper Section 6.4, "Visualizing detection
 * results with decision trees" (Figure 7). Not present in the released code.
 *
 * As in the paper:
 *   - input  = the message count vectors in their original coordinates
 *              (one attribute per message type);
 *   - labels = the PCA detection results (normal / abnormal), NOT the manual
 *              labels: "We use the automatically generated PCA detection results
 *              (normal vs. abnormal) as class labels".
 *   - output = a decision tree whose nodes test message-type counts, giving an
 *              operator-readable summary of what PCA flags.
 *
 * The paper used RapidMiner [21]. Its decision tree learner follows C4.5 as
 * described in Witten & Frank [34], whose reference implementation is Weka J48.
 * Weka 3.5.7 already ships in lib/weka.jar, so J48 is used here.
 *
 * Node labels use the message templates from col_header.txt, with "(.*)" replaced
 * by "#" as in Figure 7.
 *
 * usage: offline.DecisionTreeVis <matrix> <detection_normN.txt> <col_header.txt> <output dir>
 *          [min instances per leaf, default 100]
 */
public class DecisionTreeVis {

	public static void main(String[] args) throws Exception {
		if (args.length < 4) {
			System.err.println("usage: offline.DecisionTreeVis <matrix> <detection_normN.txt> <col_header.txt> <output dir> [minLeaf]");
			System.exit(1);
		}
		File matrix = new File(args[0]);
		File detections = new File(args[1]);
		File header = new File(args[2]);
		File outDir = new File(args[3]);
		int minLeaf = args.length > 4 ? Integer.parseInt(args[4]) : 100;
		outDir.mkdirs();

		// message type names ("1.Adding an already existing block (.*)\t2....")
		BufferedReader hr = new BufferedReader(new FileReader(header));
		String[] cols = hr.readLine().split("\t");
		hr.close();

		FastVector attrs = new FastVector();
		for (int j = 0; j < cols.length; j++) {
			String name = cols[j].replaceFirst("^[0-9]+\\.", "")
					.replace("(.*)", "#").replace("([-]?[0-9]+)", "#")
					.replace("\\", "").trim();
			attrs.addElement(new Attribute((j + 1) + ": " + name));
		}
		FastVector cls = new FastVector();
		cls.addElement("normal");
		cls.addElement("abnormal");
		attrs.addElement(new Attribute("PCA", cls));

		BufferedReader mr = new BufferedReader(new FileReader(matrix));
		BufferedReader dr = new BufferedReader(new FileReader(detections));
		ArrayList<double[]> rows = new ArrayList<double[]>();
		String line;
		while ((line = mr.readLine()) != null) {
			line = line.trim();
			if (line.length() == 0 || line.startsWith("%"))
				continue;
			String[] t = line.split("\\s+");
			String[] d = dr.readLine().split("\t");
			double[] v = new double[cols.length + 1];
			// t[0] is the dummy timestamp, t[1..n] the counts, last token the block id
			for (int j = 0; j < cols.length; j++)
				v[j] = Double.parseDouble(t[j + 1]);
			v[cols.length] = d[3].equals("abnormal") ? 1 : 0;
			rows.add(v);
		}
		mr.close();
		dr.close();

		Instances data = new Instances("hdfs_message_count", attrs, rows.size());
		for (double[] v : rows)
			data.add(new Instance(1.0, v));
		data.setClassIndex(cols.length);
		System.err.println("instances = " + data.numInstances());

		J48 tree = new J48();
		tree.setMinNumObj(minLeaf);   // keeps the tree small enough to read, like Figure 7
		tree.buildClassifier(data);

		// training-set agreement with PCA
		int agree = 0;
		for (int i = 0; i < data.numInstances(); i++)
			if (tree.classifyInstance(data.instance(i)) == data.instance(i).classValue())
				agree++;

		String text = tree.toString();
		PrintWriter out = new PrintWriter(new BufferedWriter(new FileWriter(new File(outDir, "decision_tree.txt"))));
		out.println("Decision tree explaining PCA detection results (paper Figure 7)");
		out.println("labels = PCA output from " + detections.getName() + ", minimum instances per leaf = " + minLeaf);
		out.printf("agreement with PCA labels = %.4f (%d of %d)%n%n", agree / (double) data.numInstances(), agree, data.numInstances());
		out.println(text);
		out.close();

		PrintWriter dot = new PrintWriter(new BufferedWriter(new FileWriter(new File(outDir, "decision_tree.dot"))));
		dot.println(tree.graph());
		dot.close();

		System.out.println(text);
		System.out.printf("agreement with PCA labels = %.4f%n", agree / (double) data.numInstances());
		System.out.println("written: " + new File(outDir, "decision_tree.txt").getAbsolutePath());
		System.out.println("graph:   " + new File(outDir, "decision_tree.dot").getAbsolutePath()
				+ "  (render with Graphviz, e.g. dot -Tpng decision_tree.dot -o tree.png)");
	}
}
