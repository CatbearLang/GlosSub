import Foundation
import FoundationModels
import Translation

// Demo adapter for short Japanese to Spanish clips on Apple Silicon.
typealias Schema = DynamicGenerationSchema
func field(_ name: String, _ description: String, _ type: Schema = Schema(type: String.self)) -> Schema.Property {
    .init(name: name, description: description, schema: type)
}

@main struct DemoEngine {
    static func translate(_ input: String, using translator: TranslationSession) async throws {
        let response = try await translator.translate(input)
        let data = try JSONEncoder().encode(["t": response.targetText])
        print(String(decoding: data, as: UTF8.self))
    }

    static func main() async {
        do {
            let input = String(decoding: FileHandle.standardInput.readDataToEndOfFile(), as: UTF8.self)
            if CommandLine.arguments[1] == "translate-installed" {
                // This initializer can use only models already on this Mac.
                let source = Locale.Language(identifier: "ja")
                let target = Locale.Language(identifier: "es")
                if #available(macOS 26.4, *) {
                    for strategy: TranslationSession.Strategy in [.highFidelity, .lowLatency] {
                        let translator = TranslationSession(installedSource: source, target: target,
                                                            preferredStrategy: strategy)
                        if await translator.isReady {
                            try await translate(input, using: translator)
                            return
                        }
                    }
                } else {
                    let translator = TranslationSession(installedSource: source, target: target)
                    if await translator.isReady {
                        try await translate(input, using: translator)
                        return
                    }
                }
                exit(3)
            }
            let session = LanguageModelSession(instructions: "Eres docente de japonés para hispanohablantes. Escribe en español natural. Nunca uses inglés para explicar.")
            let root: Schema
            let instruction: String
            switch CommandLine.arguments[1] {
            case "translate":
                instruction = "Traduce este diálogo japonés al español. Conserva el sentido y no añadas explicaciones."
                root = Schema(name: "Traduccion", properties: [field("t", "Frase traducida al español con puntuación")])
            case "align":
                instruction = "Alinea el original japonés numerado con la traducción en español. Agrupa en bloques de significado. Usa solo los índices indicados, sin repetirlos, y copia fragmentos exactos del español."
                let pair = Schema(name: "Par", properties: [
                    field("s", "Índices de palabras japonesas", Schema(arrayOf: Schema(type: Int.self), minimumElements: 1, maximumElements: 6)),
                    field("t", "Fragmento exacto de la traducción española")
                ])
                root = Schema(name: "Alineacion", properties: [
                    field("g", "Bloques en orden de lectura del español", Schema(arrayOf: pair, minimumElements: 1, maximumElements: 5))
                ])
            default:
                instruction = "Explica la expresión seleccionada en su contexto. Escribe todo en español excepto el lema y el ejemplo en japonés y la pronunciación en letras latinas."
                root = Schema(name: "Glosa", properties: [
                    field("lemma", "Forma de diccionario en japonés"), field("reading", "Pronunciación en rōmaji"),
                    field("pos", "Categoría gramatical en español"), field("contextual_meaning", "Significado breve en español en esta frase"),
                    field("literal_meaning", "Sentido literal en español"),
                    field("register", "Registro", Schema(name: "Registro", anyOf: ["polite", "formal", "neutral", "casual", "literary", "slang"])),
                    field("grammar_note", "Una frase breve en español sobre su uso"), field("example_src", "Ejemplo breve en japonés"),
                    field("example_tgt", "Traducción del ejemplo al español")
                ])
            }
            let result = try await session.respond(to: instruction + "\n" + input,
                schema: GenerationSchema(root: root, dependencies: []), options: GenerationOptions(
                    temperature: 0, maximumResponseTokens: 512))
            print(result.content.jsonString)
        } catch LanguageModelSession.GenerationError.guardrailViolation {
            exit(2)
        } catch {
            FileHandle.standardError.write(Data("\(type(of: error))\n".utf8))
            exit(1)
        }
    }
}
