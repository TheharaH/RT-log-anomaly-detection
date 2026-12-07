package offline;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.FileReader;
import java.io.FileWriter;
import java.io.PrintWriter;

/**
 * ADDED FOR THE SOSP'09 REPLICATION. Offline step: prepare the released
 * message count matrix (200nodes/rawTFVector.txt) for pca.PCATrain.
 *
 * pca.PCATrain and pca.PCADetection read rows of the form
 *     <timestamp> c1 c2 ... cn <identifier>
 * and skip the first column as a timestamp. The authors' online.FormatConvert
 * adds the dummy timestamp "123456", but it only reads the older file layout,
 * where the block id is on its own "% ===blk_x===" line. The released file uses
 *     c1 c2 ... c29  %%blk_x
 * so this class does the same job for that layout:
 *     123456 c1 c2 ... c29 %blk_x
 * Counts are copied unchanged.
 *
 * 78 rows carry exception text after the block id. This is an artefact of the
 * authors' parser on message type 14 ("Exception in receiveBlock for block (.*) (.*)").
 * The text is dropped and the row is kept, so the matrix keeps the 575,139 rows
 * the paper reports (Section 6.3).
 *
 * usage: offline.PrepareMatrix <rawTFVector.txt> <output matrix>
 */
public class PrepareMatrix {

	public static void main(String[] args) throws Exception {
		if (args.length != 2) {
			System.err.println("usage: offline.PrepareMatrix <rawTFVector.txt> <output matrix>");
			System.exit(1);
		}
		BufferedReader in = new BufferedReader(new FileReader(args[0]));
		PrintWriter out = new PrintWriter(new BufferedWriter(new FileWriter(args[1])));
		String line;
		int rows = 0, trimmed = 0;
		while ((line = in.readLine()) != null) {
			line = line.trim();
			if (line.length() == 0)
				continue;
			String[] t = line.split("\\s+");
			int idPos = -1;
			for (int i = 0; i < t.length; i++) {
				if (t[i].startsWith("%%")) {
					idPos = i;
					break;
				}
			}
			if (idPos < 0)
				throw new RuntimeException("no block id in row: " + line);
			if (idPos != t.length - 1)
				trimmed++;
			StringBuilder sb = new StringBuilder("123456");
			for (int i = 0; i < idPos; i++)
				sb.append(' ').append(t[i]);
			sb.append(' ').append(t[idPos].substring(1)); // "%%blk_x" -> "%blk_x"
			out.println(sb);
			rows++;
		}
		in.close();
		out.close();
		System.err.println("rows written = " + rows + " (rows with trailing text trimmed = " + trimmed + ")");
	}
}
